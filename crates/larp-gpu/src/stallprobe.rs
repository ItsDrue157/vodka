//! Where a stalled thread's time goes: on while `LARP_THIN_TRACE_MS` or
//! `LARP_HEAP_TRACE_MS` is set ([`on`]), one load and a branch otherwise.
//!
//! Four measures, all read from the log of an ordinary build:
//! - the waits inside a chunk of a deferred list ([`span`], [`timed`]): which
//!   lock or host call the thread stood at, and what is left unexplained
//!   ([`chunk`]);
//! - who held the heap pass's lock while another waited ([`pass_lock`]);
//! - the stages of a submission ([`enter`], [`to`], called by
//!   `crate::submitzones`), summed over the threads of a frame;
//! - the title's side of a frame: the longest time between two of its
//!   submissions, page faults and free memory ([`frame`]).
//!
//! `QueryThreadCycleTime` counts at the rate of the time-stamp counter on
//! current CPUs, whatever the core's clock: cycles are turned into time on a
//! CPU ([`cpu_us`]), and never say how fast the core ran.

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use std::time::{Duration, Instant};

/// A thread off the CPU for this long in one piece of work is said.
const SAID_US: u64 = 10_000;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = ["LARP_THIN_TRACE_MS", "LARP_HEAP_TRACE_MS"].iter().any(|key| {
            std::env::var(key).ok().and_then(|raw| raw.trim().parse::<u64>().ok()).is_some_and(|ms| ms != 0)
        });
        if on {
            clock();
        }
        on
    })
}

// ---------------------------------------------------------------------------
// Time on a CPU.

#[cfg(windows)]
pub(crate) fn thread_cycles() -> Option<u64> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::GetCurrentThread;

    // The windows-sys binding needs the separate WindowsProgramming feature.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: HANDLE, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0;
    // SAFETY: the pseudo-handle is valid on this thread and the output is
    // writable for the duration of the synchronous query.
    let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
    (ok != 0).then_some(cycles)
}

#[cfg(not(windows))]
pub(crate) fn thread_cycles() -> Option<u64> {
    None
}

fn tsc() -> u64 {
    // SAFETY: every x86-64 CPU has the counter.
    #[allow(unused_unsafe)]
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// When the probe began, and the time-stamp counter then.
fn clock() -> &'static (Instant, u64) {
    static CLOCK: OnceLock<(Instant, u64)> = OnceLock::new();
    CLOCK.get_or_init(|| (Instant::now(), tsc()))
}

/// Thread cycles as microseconds on a CPU.
pub(crate) fn cpu_us(cycles: u64) -> u64 {
    let (at, first) = *clock();
    scaled(cycles, at.elapsed().as_micros() as u64, tsc().saturating_sub(first))
}

/// `cycles` in microseconds, where `ticks` of the counter took `us`.
fn scaled(cycles: u64, us: u64, ticks: u64) -> u64 {
    if ticks == 0 {
        return 0;
    }
    (u128::from(cycles) * u128::from(us) / u128::from(ticks)) as u64
}

fn cycles_since(before: Option<u64>) -> u64 {
    match (before, thread_cycles()) {
        (Some(before), Some(now)) => now.saturating_sub(before),
        _ => 0,
    }
}

fn ms(us: u64) -> f64 {
    us as f64 / 1e3
}

/// The calling thread's priority now (`i32::MAX`: not known). Read before
/// the pass's own boost ends.
pub(crate) fn priority() -> i32 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    // SAFETY: a plain query on the calling thread's pseudo-handle.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

// ---------------------------------------------------------------------------
// Waits of a thread.

/// What a thread stood at. Locks are timed only where found held; the last
/// three are whole calls, whose time on the CPU is told apart.
#[derive(Clone, Copy)]
pub(crate) enum Wait {
    /// The heap pass's lock (`State::heap_buffers`).
    HeapPass,
    /// A persistent table being rewritten (`list::thin::reading`).
    Tables,
    /// The table of title buffers (`crate::shadow`).
    Buffers,
    /// The making of a view heap's slot.
    Slot,
    /// A host copy of a title buffer being made.
    Copy,
    /// Upload memory being made.
    Staging,
    /// A pipeline a draw needs, waited for or made here.
    Pipeline,
}

const WAITS: usize = Wait::Pipeline as usize + 1;
const WAIT_NAMES: [&str; WAITS] = ["heap_pass", "tables", "buffers", "slot", "copy", "staging", "pipeline"];

/// A thread's waits so far, and the host copies it made.
#[derive(Clone, Copy)]
pub(crate) struct Waits {
    ns: [u64; WAITS],
    cycles: [u64; WAITS],
    pub(crate) copies: u64,
    pub(crate) copy_bytes: u64,
}

impl Waits {
    const NONE: Waits = Waits { ns: [0; WAITS], cycles: [0; WAITS], copies: 0, copy_bytes: 0 };

    /// What came after `before` on the same thread.
    pub(crate) fn since(self, before: Waits) -> Waits {
        Waits {
            ns: std::array::from_fn(|i| self.ns[i].saturating_sub(before.ns[i])),
            cycles: std::array::from_fn(|i| self.cycles[i].saturating_sub(before.cycles[i])),
            copies: self.copies.saturating_sub(before.copies),
            copy_bytes: self.copy_bytes.saturating_sub(before.copy_bytes),
        }
    }

    /// Microseconds in these waits with the thread off the CPU.
    fn off_us(&self) -> u64 {
        self.ns.iter().zip(self.cycles).map(|(ns, cycles)| (ns / 1_000).saturating_sub(cpu_us(cycles))).sum()
    }
}

/// `name=wall/cpu` in milliseconds, those that took any time.
impl fmt::Display for Waits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for i in 0..WAITS {
            let us = self.ns[i] / 1_000;
            if us == 0 {
                continue;
            }
            if !first {
                f.write_str(",")?;
            }
            first = false;
            write!(f, "{}={:.2}/{:.2}", WAIT_NAMES[i], ms(us), ms(cpu_us(self.cycles[i])))?;
        }
        if first { f.write_str("none") } else { Ok(()) }
    }
}

thread_local! {
    static WAITED: Cell<Waits> = const { Cell::new(Waits::NONE) };
    /// In a span: what it meets inside is its own time, counted once.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// The calling thread's waits so far.
pub(crate) fn waits() -> Waits {
    WAITED.get()
}

/// Counts a wait or call until it goes.
#[must_use]
pub(crate) struct Span(Option<(Wait, Instant, Option<u64>)>);

pub(crate) fn span(what: Wait) -> Span {
    if on() { Span::open(what) } else { Span(None) }
}

impl Span {
    fn open(what: Wait) -> Span {
        if INSIDE.replace(true) {
            return Span(None);
        }
        Span(Some((what, Instant::now(), thread_cycles())))
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let Some((what, at, cycles)) = self.0.take() else { return };
        INSIDE.set(false);
        let mut waited = WAITED.get();
        waited.ns[what as usize] += at.elapsed().as_nanos() as u64;
        waited.cycles[what as usize] += cycles_since(cycles);
        WAITED.set(waited);
    }
}

/// A host copy of `bytes` was made on this thread.
pub(crate) fn copy_made(bytes: u64) {
    if on() {
        let mut waited = WAITED.get();
        waited.copies += 1;
        waited.copy_bytes += bytes;
        WAITED.set(waited);
    }
}

/// What `wait` gives, its time counted only if `at_once` had nothing.
pub(crate) fn timed<T>(what: Wait, at_once: impl FnOnce() -> Option<T>, wait: impl FnOnce() -> T) -> T {
    if !on() {
        return wait();
    }
    if let Some(got) = at_once() {
        return got;
    }
    let _span = span(what);
    wait()
}

fn free<G>(tried: Result<G, TryLockError<G>>) -> Option<G> {
    match tried {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

pub(crate) fn read<T>(what: Wait, lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    timed(what, || free(lock.try_read()), || lock.read().unwrap_or_else(|e| e.into_inner()))
}

pub(crate) fn write<T>(what: Wait, lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    timed(what, || free(lock.try_write()), || lock.write().unwrap_or_else(|e| e.into_inner()))
}

/// The heap pass's lock. A long wait for it names the thread that had it
/// when the wait began.
pub(crate) fn pass_lock(lock: &Mutex<()>) -> MutexGuard<'_, ()> {
    static HOLDER: AtomicU32 = AtomicU32::new(0);
    if !on() {
        return lock.lock().unwrap_or_else(|e| e.into_inner());
    }
    let guard = free(lock.try_lock()).unwrap_or_else(|| {
        let holder = HOLDER.load(Relaxed);
        let at = Instant::now();
        let guard = {
            let _span = span(Wait::HeapPass);
            lock.lock().unwrap_or_else(|e| e.into_inner())
        };
        let waited = at.elapsed().as_micros() as u64;
        if waited >= SAID_US {
            tracing::info!(
                waited_ms = ms(waited),
                tid = crate::host::thread_id(),
                worker = crate::list::thin_translator(),
                holder,
                "stall probe: waited for another thread's heap pass"
            );
        }
        guard
    });
    HOLDER.store(crate::host::thread_id(), Relaxed);
    guard
}

/// A translated chunk of a deferred list: said if its thread was off the CPU
/// for long. `unexplained_ms` is the part no timed wait covers: preemption,
/// a page fault, or a wait that has no probe. `required`: a submission had
/// asked for its list by the chunk's end.
pub(crate) fn chunk(took: Duration, cycles: Option<u64>, waited: Waits, calls: u64, worker: bool, required: bool) {
    let Some(cycles) = cycles else { return };
    let (took, cpu) = (took.as_micros() as u64, cpu_us(cycles));
    let off = took.saturating_sub(cpu);
    if off < SAID_US {
        return;
    }
    tracing::info!(
        took_ms = ms(took),
        cpu_ms = ms(cpu),
        unexplained_ms = ms(off.saturating_sub(waited.off_us())),
        waits = %waited,
        copies = waited.copies,
        copies_mb = waited.copy_bytes as f64 / 1e6,
        calls,
        worker,
        required,
        tid = crate::host::thread_id(),
        "stall probe: a chunk's thread was off the CPU (waits: wall/cpu ms)"
    );
}

/// A rewrite of the title's persistent tables has let its locks go.
pub(crate) fn rewrote(since: Instant, tables: u32) {
    let took = since.elapsed().as_micros() as u64;
    if tables != 0 && took >= SAID_US {
        tracing::info!(
            took_ms = ms(took),
            tables,
            tid = crate::host::thread_id(),
            "stall probe: a rewrite of persistent tables kept draws out"
        );
    }
}

// ---------------------------------------------------------------------------
// The stages of a submission.

const STAGES: usize = crate::submitzones::Place::COUNT;

static STAGE_US: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];
static STAGE_CYCLES: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];

thread_local! {
    /// The stage this thread is in, since when, and its cycles then.
    static STAGE: Cell<Option<(usize, Instant, Option<u64>)>> = const { Cell::new(None) };
}

fn stage_begins(stage: Option<usize>) {
    if let Some((was, at, cycles)) = STAGE.take() {
        STAGE_US[was].fetch_add(at.elapsed().as_micros() as u64, Relaxed);
        STAGE_CYCLES[was].fetch_add(cycles_since(cycles), Relaxed);
    }
    STAGE.set(stage.map(|stage| (stage, Instant::now(), thread_cycles())));
}

/// In a place until it goes; the stage it interrupts goes on after it, and
/// does not count the time between.
pub(crate) struct Entered(Option<usize>);

pub(crate) fn enter(stage: usize) -> Option<Entered> {
    on().then(|| Entered::open(stage))
}

impl Entered {
    fn open(stage: usize) -> Entered {
        let outer = STAGE.get().map(|s| s.0);
        stage_begins(Some(stage));
        Entered(outer)
    }
}

impl Drop for Entered {
    fn drop(&mut self) {
        stage_begins(self.0);
    }
}

/// The next stage of the place this thread is in.
pub(crate) fn to(stage: usize) {
    if on() && STAGE.get().is_some() {
        stage_begins(Some(stage));
    }
}

/// `name=wall/cpu` in milliseconds, the stages of at least half of one.
struct Stages([u64; STAGES], [u64; STAGES]);

impl fmt::Display for Stages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for i in 0..STAGES {
            if self.0[i] < 500 {
                continue;
            }
            if !first {
                f.write_str(",")?;
            }
            first = false;
            write!(f, "{}={:.1}/{:.1}", crate::submitzones::Place::NAMES[i], ms(self.0[i]), ms(cpu_us(self.1[i])))?;
        }
        if first { f.write_str("none") } else { Ok(()) }
    }
}

// ---------------------------------------------------------------------------
// The title's side of a frame.

/// The title's submissions since the last present.
struct Title {
    presented: Option<Instant>,
    first: Option<Instant>,
    /// Where the last one returned, on which thread, with its cycles.
    ended: Option<(Instant, u32, Option<u64>)>,
    count: u32,
    gap_us: u64,
    /// The thread's time on the CPU in that gap (`None`: two threads).
    gap_cpu_us: Option<u64>,
    faults: u32,
}

static TITLE: Mutex<Title> = Mutex::new(Title {
    presented: None,
    first: None,
    ended: None,
    count: 0,
    gap_us: 0,
    gap_cpu_us: None,
    faults: 0,
});

fn title() -> MutexGuard<'static, Title> {
    TITLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A submission of the title's, from its call to its return.
pub(crate) struct Submission(());

pub(crate) fn title_submits() -> Option<Submission> {
    if !on() {
        return None;
    }
    let (now, tid, cycles) = (Instant::now(), crate::host::thread_id(), thread_cycles());
    let mut t = title();
    t.count += 1;
    t.first.get_or_insert(now);
    if let Some((ended, by, before)) = t.ended {
        let gap = now.saturating_duration_since(ended).as_micros() as u64;
        if gap > t.gap_us {
            t.gap_us = gap;
            t.gap_cpu_us = match (before, cycles) {
                (Some(before), Some(cycles)) if by == tid => Some(cpu_us(cycles.saturating_sub(before))),
                _ => None,
            };
        }
    }
    Some(Submission(()))
}

impl Drop for Submission {
    fn drop(&mut self) {
        let ended = (Instant::now(), crate::host::thread_id(), thread_cycles());
        title().ended = Some(ended);
    }
}

/// Page faults of the process since it began (soft ones too).
fn faults() -> u32 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a plain structure, all zeros valid.
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: a query into the structure above, its size stated.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 { 0 } else { c.PageFaultCount }
}

/// What was gathered between two presents.
pub(crate) struct Frame {
    stages: Stages,
    first_us: Option<u64>,
    since_last_us: Option<u64>,
    count: u32,
    gap_us: u64,
    gap_cpu_us: Option<u64>,
    faults: u32,
}

/// Takes what was gathered since the last present, at every present.
pub(crate) fn frame(now: Instant) -> Option<Frame> {
    if !on() {
        return None;
    }
    let stages = Stages(
        STAGE_US.each_ref().map(|v| v.swap(0, Relaxed)),
        STAGE_CYCLES.each_ref().map(|v| v.swap(0, Relaxed)),
    );
    let faults_now = faults();
    let mut t = title();
    let before = t.presented.replace(now);
    let first = t.first.take();
    Some(Frame {
        stages,
        first_us: before.zip(first).map(|(before, first)| first.saturating_duration_since(before).as_micros() as u64),
        since_last_us: t.ended.map(|(at, ..)| now.saturating_duration_since(at).as_micros() as u64),
        count: std::mem::take(&mut t.count),
        gap_us: std::mem::take(&mut t.gap_us),
        gap_cpu_us: t.gap_cpu_us.take(),
        faults: faults_now.wrapping_sub(std::mem::replace(&mut t.faults, faults_now)),
    })
}

impl Frame {
    /// Says it, for a frame that took long. The stages are sums over threads
    /// that run side by side: they do not add up to the frame.
    pub(crate) fn report(&self) {
        let or_none = |us: Option<u64>| us.map_or(-1.0, ms);
        tracing::warn!(
            first_submit_ms = or_none(self.first_us),
            last_submit_to_present_ms = or_none(self.since_last_us),
            submits = self.count,
            longest_title_gap_ms = ms(self.gap_us),
            longest_title_gap_cpu_ms = or_none(self.gap_cpu_us),
            page_faults = self.faults,
            ram_free_mb = crate::host::available_physical_ram().unwrap_or(0) >> 20,
            stages = %self.stages,
            "stall probe: the long frame's title side and stages (wall/cpu ms; -1: not known)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycles_scale_with_the_counter_and_never_divide_by_zero() {
        assert_eq!(scaled(2_500_000, 1_000, 2_500_000), 1_000);
        assert_eq!(scaled(25_000, 10_000, 25_000_000), 10);
        assert_eq!(scaled(5, 5, 0), 0);
    }

    #[test]
    fn a_wait_inside_a_call_is_counted_once_as_the_call() {
        let before = waits();
        {
            let _copy = Span::open(Wait::Copy);
            let _lock = Span::open(Wait::Buffers);
            std::thread::sleep(Duration::from_millis(2));
        }
        let got = waits().since(before);
        assert!(got.ns[Wait::Copy as usize] >= 2_000_000);
        assert_eq!(got.ns[Wait::Buffers as usize], 0);
        // The next one counts again.
        {
            let _lock = Span::open(Wait::Buffers);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(waits().since(before).ns[Wait::Buffers as usize] >= 1_000_000);
    }

    #[test]
    fn a_place_interrupts_the_stage_it_is_in_and_gives_it_back() {
        assert!(STAGE.get().is_none());
        {
            let _outer = Entered::open(1);
            stage_begins(Some(2));
            {
                let _inner = Entered::open(3);
                assert_eq!(STAGE.get().unwrap().0, 3);
            }
            assert_eq!(STAGE.get().unwrap().0, 2);
        }
        assert!(STAGE.get().is_none());
    }

    #[test]
    fn a_held_lock_is_not_free_and_a_free_one_is() {
        let lock = Mutex::new(());
        let held = free(lock.try_lock());
        assert!(held.is_some());
        assert!(free(lock.try_lock()).is_none());
    }
}
