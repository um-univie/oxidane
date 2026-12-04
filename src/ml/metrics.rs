//! The numbers a model is judged by.

/// The area under the ROC curve, by the rank-sum identity.
///
/// Equal to the chance that a randomly chosen positive scores above a randomly
/// chosen negative, which is why ties count a half. Returns `NaN` when one of
/// the classes is missing, since the question has no answer then.
pub fn roc_auc(scores: &[f64], labels: &[f64]) -> f64 {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Average the ranks of tied scores, so that a model predicting one constant
    // scores 0.5 rather than whatever the input order happened to give.
    let mut ranks = vec![0.0f64; scores.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && scores[order[end]] == scores[order[start]] {
            end += 1;
        }
        let average = (start + end - 1) as f64 / 2.0 + 1.0;
        for &index in &order[start..end] {
            ranks[index] = average;
        }
        start = end;
    }

    let positives: f64 = labels.iter().filter(|&&label| label > 0.5).count() as f64;
    let negatives = labels.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return f64::NAN;
    }
    let rank_sum: f64 = labels
        .iter()
        .zip(&ranks)
        .filter(|(label, _)| **label > 0.5)
        .map(|(_, rank)| *rank)
        .sum();
    (rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
}
