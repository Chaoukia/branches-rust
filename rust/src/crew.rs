//! A crew of worker threads for the rounds of the batch search.
//!
//! A round expands a handful of tips (about 4 on average), each in a few microseconds: a thread pool whose threads
//! sleep between jobs (rayon) spends more time waking them than expanding. The workers of a crew spin while they wait
//! for a job, so that a job starts within a fraction of a microsecond; they use their cores fully for the duration of
//! the search (the crew lives for one call to `solve`).
//!
//! A job is a function of (worker, item), run once for each item 0..len, the items being shared among the workers by
//! an atomic counter. The calling thread is worker 0 and takes part in the job.
//!
//! Synchronisation: `seq` is odd while a job is being set up and even while it is open. A worker announces itself in
//! `active` before reading the job, then checks that `seq` has not changed; the caller sets up a job only once no
//! worker is active. With sequentially consistent operations on `seq` and `active`, a worker thus never reads the job
//! while it is being written, and a job (and what it borrows) is never used after `run` returns.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread::JoinHandle;

type Job = dyn Fn(usize, usize) + Sync;

struct Shared {
    seq: AtomicU64,
    active: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    job: UnsafeCell<(*const Job, usize)>,
}

// The job is only written while no worker is active, and read by active workers (see the module documentation).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Crew {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    workers: usize,
}

impl Crew {
    /// A crew of `workers` workers, the calling thread included (0: as many as cores).
    pub fn new(workers: usize) -> Crew {
        let workers = if workers == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { workers };
        let noop: &Job = &|_, _| {};
        let shared = Arc::new(Shared {
            seq: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job: UnsafeCell::new((noop as *const Job, 0)),
        });
        let handles = (1..workers)
            .map(|w| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || worker(&shared, w))
            })
            .collect();
        Crew { shared, handles, workers }
    }

    /// Number of workers, the calling thread included.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Runs `job(worker, item)` for each item in 0..len, on the workers of the crew, and returns once all are done.
    pub fn run(&self, len: usize, job: &(dyn Fn(usize, usize) + Sync)) {
        let s = &*self.shared;
        let seq = s.seq.load(Relaxed);
        s.seq.store(seq + 1, SeqCst); // Odd: setting up.
        while s.active.load(SeqCst) != 0 {
            spin_loop();
        }
        // No worker is active, and none will read the job until seq is even again.
        let job: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), &'static Job>(job) };
        unsafe { *s.job.get() = (job, len) };
        s.next.store(0, Relaxed);
        s.done.store(0, Relaxed);
        s.seq.store(seq + 2, SeqCst); // Even: open.
        work(s, 0);
        while s.done.load(Acquire) < len {
            spin_loop();
        }
    }
}

/// Takes and runs items of the open job until none remain.
#[inline]
fn work(s: &Shared, w: usize) {
    let (job, len) = unsafe { *s.job.get() };
    loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= len {
            break;
        }
        unsafe { (*job)(w, i) };
        s.done.fetch_add(1, Release);
    }
}

fn worker(s: &Shared, w: usize) {
    let mut seen = 0u64;
    let mut idle = 0u32;
    loop {
        let seq = s.seq.load(Acquire);
        if seq != seen && seq % 2 == 0 {
            s.active.fetch_add(1, SeqCst);
            if s.seq.load(SeqCst) == seq {
                work(s, w);
                seen = seq;
            }
            s.active.fetch_sub(1, SeqCst);
            idle = 0;
            continue;
        }
        if s.stop.load(Relaxed) {
            return;
        }
        idle = idle.saturating_add(1);
        if idle < 1 << 16 {
            spin_loop();
        } else {
            std::thread::yield_now(); // Waiting long (e.g. a progress report): let other threads run.
        }
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// A raw pointer that can be shared with the workers of a crew, for buffers each used by a single worker.
pub struct SendPtr<T>(pub *mut T);

// Copy for any T (the derive would require T: Copy).
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}

unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline(always)]
    pub fn get(self) -> *mut T {
        self.0
    }
}
