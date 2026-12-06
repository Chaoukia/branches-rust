//! Binary heap on a slice, ordered by a `better` predicate (the best element at index 0), as Python's heapq.
//!
//! In a queue of a branch, no two entries are equivalent (they have different attributes, which break the ties), so
//! the order is total: whatever the layout of the heap, its top is the same as heapq's.

#[inline]
pub fn sift_down<T: Copy>(h: &mut [T], mut i: usize, better: impl Fn(&T, &T) -> bool) {
    let n = h.len();
    let x = h[i];
    loop {
        let l = 2 * i + 1;
        if l >= n {
            break;
        }
        let mut c = l;
        if l + 1 < n && better(&h[l + 1], &h[l]) {
            c = l + 1;
        }
        if better(&h[c], &x) {
            h[i] = h[c];
            i = c;
        } else {
            break;
        }
    }
    h[i] = x;
}

pub fn heapify<T: Copy>(h: &mut [T], better: impl Fn(&T, &T) -> bool) {
    for i in (0..h.len() / 2).rev() {
        sift_down(h, i, &better);
    }
}

/// Replaces the top of the heap with `x` and restores the heap (heapq.heapreplace).
#[inline]
pub fn replace_top<T: Copy>(h: &mut [T], x: T, better: impl Fn(&T, &T) -> bool) {
    h[0] = x;
    sift_down(h, 0, better);
}
