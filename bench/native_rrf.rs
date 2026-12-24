// Experimental kernel only. Dense identifiers are assigned in first-seen order.
// The Python benchmark owns every input/output buffer for the duration of the call.
// No Python runtime, database, network, or third-party crates are required.
use std::slice;

#[no_mangle]
pub unsafe extern "C" fn hippo_rrf_top_k(
    ids_ptr: *const u32,
    ids_len: usize,
    offsets_ptr: *const usize,
    offsets_len: usize,
    docs: usize,
    rank_constant: f64,
    limit: usize,
    result_ids: *mut u32,
    result_scores: *mut f64,
) -> i64 {
    // Caller must provide valid, non-overlapping buffers of the declared lengths.
    // This is a private benchmark ABI, not a public/untrusted interface.
    if ids_ptr.is_null() || offsets_ptr.is_null() || result_ids.is_null()
        || result_scores.is_null() || ids_len == 0 || offsets_len < 2
        || docs == 0 || docs > ids_len || docs > u32::MAX as usize
        || limit == 0 || !rank_constant.is_finite() || rank_constant <= 0.0
    {
        return -1;
    }

    let ids = slice::from_raw_parts(ids_ptr, ids_len);
    let offsets = slice::from_raw_parts(offsets_ptr, offsets_len);
    if offsets[0] != 0 || offsets[offsets_len - 1] != ids_len
        || offsets.windows(2).any(|w| w[0] > w[1] || w[1] > ids_len)
    {
        return -2;
    }
    let mut scores = vec![0.0_f64; docs];
    for window in offsets.windows(2) {
        for (i, &id) in ids[window[0]..window[1]].iter().enumerate() {
            if id as usize >= docs {
                return -3;
            }
            scores[id as usize] += 1.0 / (rank_constant + i as f64 + 1.0);
        }
    }

    let mut candidates: Vec<usize> = (0..docs).filter(|&i| scores[i] > 0.0).collect();
    let top = limit.min(candidates.len());
    let cmp = |a: &usize, b: &usize| {
        scores[*b].total_cmp(&scores[*a]).then_with(|| a.cmp(b))
    };
    if top < candidates.len() {
        candidates.select_nth_unstable_by(top, cmp);
        candidates.truncate(top);
    }
    candidates.sort_unstable_by(cmp);
    let out_ids = slice::from_raw_parts_mut(result_ids, limit);
    let out_scores = slice::from_raw_parts_mut(result_scores, limit);
    for (i, id) in candidates.into_iter().enumerate() {
        out_ids[i] = id as u32;
        out_scores[i] = scores[id];
    }
    top as i64
}
