import type { RunSummary, ViewId } from '../types/api';

/**
 * Picks the most informative analysis view for a given run based on its
 * server-reported `available_artifacts` (falling back to `suite`).
 */
export function bestViewForRun(
  run: Pick<RunSummary, 'available_artifacts' | 'suite'> | null | undefined,
): ViewId {
  if (!run) return 'overview';
  const arts = new Set(run.available_artifacts ?? []);
  if (
    arts.has('concurrency_matrix') ||
    arts.has('dspark_depth') ||
    arts.has('release_offload') ||
    arts.has('pareto_sweep') ||
    arts.has('security_checks')
  ) {
    return 'serving';
  }
  if (arts.has('lora_svd') || arts.has('layer_drift') || arts.has('moe_router_drift') || arts.has('ccf_preview')) {
    return 'surgery';
  }
  if (arts.has('canary_pyramid') || arts.has('tc01_matrix') || arts.has('sniper_bank')) {
    return 'canary';
  }
  if (arts.has('causal_swap') || arts.has('dla_waterfall') || arts.has('logit_lens') || arts.has('knockout') || arts.has('steering_holdout')) {
    return 'causal';
  }
  if (arts.has('kl_domains') || arts.has('kl_ecdf') || arts.has('calibration_ece') || arts.has('reasoning_hist')) {
    return 'fidelity';
  }

  switch (run.suite) {
    case 'lora_svd':
    case 'layer_drift':
    case 'ccf_surgery':
      return 'surgery';
    case 'canary_tier0':
      return 'canary';
    case 'knockout':
      return 'causal';
    case 'scale_sweep':
    case 'security_gate':
    case 'serving_and_overlays':
      return 'serving';
    case 'fidelity_kl':
    case 'decision_calibration':
      return 'fidelity';
    default:
      return 'fidelity';
  }
}
