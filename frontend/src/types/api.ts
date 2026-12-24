/**
 * Canonical FlareLab REST & WebSocket contract types (`api/v1/*`).
 * Mirrors docs/API_CONTRACT.md as the single frontend type owner.
 */

export type GateStatus = 'pass' | 'fail' | 'warn' | 'skip';
export type DeltaDirection = 'improved' | 'regressed' | 'neutral';
export type JobStatus = 'queued' | 'running' | 'completed' | 'succeeded' | 'failed';
export type ThemeMode = 'dark' | 'light';

export type ViewId =
  | 'overview'
  | 'fidelity'
  | 'surgery'
  | 'canary'
  | 'causal'
  | 'serving'
  | 'launcher';

export type JobKind =
  | 'inspect_lora'
  | 'kl_eval'
  | 'scale_sweep'
  | 'layer_drift'
  | 'decision_calibration'
  | 'knockout'
  | 'canary_tier0'
  | 'security_gate'
  | 'ccf_surgery'
  | 'surgery_compress_lora'
  | 'surgery_merge_loras'
  | 'ingest';

export interface HealthResponse {
  status: string;
  version: string;
  db_runs: number;
  targets: number;
  active_jobs: number;
}

export interface TargetDescriptor {
  alias: string;
  hardware_class: string;
  model_hint: string;
  has_admin_auth: boolean;
  has_serving_auth: boolean;
  has_gateway?: boolean;
  tags?: string[];
  last_probe?: TargetProbeResponse | null;
}

export interface TargetCapabilities {
  observatory: boolean;
  scored_prefill: boolean;
  teacher_forced_eval: boolean;
  layer_stats: boolean;
  knockout_eval: boolean;
  traces: boolean;
  loras: boolean;
  steering: boolean;
  router_bias: boolean;
  engram_overlay: boolean;
  lexotomy: boolean;
  [key: string]: boolean;
}

export interface TargetProbeResponse {
  alias: string;
  reachable: boolean;
  latency_ms: number | null;
  model_id: string | null;
  world_size: number | null;
  num_layers: number | null;
  hidden_size: number | null;
  vocab_size: number | null;
  kv_max_tokens: number | null;
  kv_used_tokens: number | null;
  vision_enabled: boolean | null;
  capabilities: TargetCapabilities;
  sockets: {
    loras?: Record<string, unknown>;
    steering?: Record<string, unknown>;
    router_bias?: Record<string, unknown>;
    engram_overlay?: Record<string, unknown>;
    lexotomy?: Record<string, unknown>;
    [key: string]: unknown;
  };
  error: string | null;
}

export interface RunTargetMeta {
  endpoint_alias: string;
  hardware_class: string;
  model_id: string;
  core_id?: string | null;
  vision_enabled: boolean;
  reasoning_mode?: string | null;
  reasoning_effort?: string | null;
}

export interface RunInterventionMeta {
  kind: string;
  adapter_name?: string | null;
  adapter_digest?: string | null;
  lora_scale?: number | null;
  span_lora_name?: string | null;
  span_lora_scale?: number | null;
  steering_profile?: string | null;
  router_profile?: string | null;
  engram_profile?: string | null;
  lexotomy_active?: boolean;
}

export interface RunCorpusMeta {
  name: string;
  sha256: string;
  num_windows: number;
  scored_tokens: number;
}

export interface GateCheck {
  name: string;
  status: GateStatus;
  measured: number | string | boolean | null;
  threshold: string;
  unit?: string;
  note?: string;
}

export interface RunGates {
  overall_pass: boolean;
  passed_count: number;
  failed_count: number;
  warn_count: number;
  checks: GateCheck[];
}

export interface RunSummary {
  run_id: string;
  campaign: string;
  suite: string;
  title: string;
  created_at: string;
  is_baseline: boolean;
  baseline_run_id: string | null;
  target: RunTargetMeta;
  intervention: RunInterventionMeta;
  corpus: RunCorpusMeta;
  summary_metrics: Record<string, number | string | boolean | null>;
  gates: RunGates;
  tags: string[];
  available_artifacts?: string[];
}

export interface ParetoOverviewPoint {
  run_id: string;
  label: string;
  campaign: string;
  lora_scale: number | null;
  anchor_kl_fwd: number | null;
  target_gain: number | null;
  dspark_tau: number | null;
  decode_c1_code: number | null;
  overall_pass: boolean;
}

export interface OverviewResponse {
  campaigns: string[];
  total_runs: number;
  pass_rate: number;
  pinned_baselines: Record<string, string>;
  pareto_points: ParetoOverviewPoint[];
  latest_runs: RunSummary[];
}

// --- 24 Canonical Artifact Payloads ---

export interface KlDomainRow {
  domain: string;
  kl_fwd_mean: number;
  kl_rev_mean: number;
  jsd_mean: number;
  kl_fwd_p95: number;
  delta_nll: number;
  top1_flip_rate: number;
  top5_flip_rate: number;
  rank_shift_mean: number;
  scored_tokens: number;
}

export interface KlDomainsArtifact {
  domains: KlDomainRow[];
}

export interface KlEcdfArtifact {
  x_kl: number[];
  y_cdf: number[];
  p50: number;
  p95: number;
  p99: number;
}

export interface TokenProbItem {
  token: string;
  prob: number;
}

export interface WorstTokenFlip {
  prompt_id: string;
  domain: string;
  position: number;
  context_tail: string;
  target_token: string;
  kl_nats: number;
  base_top5: TokenProbItem[];
  cand_top5: TokenProbItem[];
}

export interface CalibrationBin {
  bin_center: number;
  confidence: number;
  accuracy: number;
  count: number;
}

export interface CalibrationQuestion {
  id: string;
  raw_p: number;
  pmi_p: number;
  correct: boolean;
  valid_mass: number;
}

export interface CalibrationEceArtifact {
  ece: number;
  brier: number;
  raw_accuracy: number;
  pmi_accuracy: number;
  valid_mass_mean: number;
  bins: CalibrationBin[];
  questions?: CalibrationQuestion[];
}

export interface ReasoningHistArtifact {
  think_tokens_bins: number[];
  think_counts_base: number[];
  think_counts_cand: number[];
  answer_tokens_bins: number[];
  answer_counts_base: number[];
  answer_counts_cand: number[];
  entropy_bins: number[];
  entropy_base: number[];
  entropy_cand: number[];
  cjk_count: number;
  loop_count: number;
}

export interface LoraSvdScreePoint {
  rank_idx: number;
  sigma: number;
  cum_energy: number;
}

export interface LoraSvdModule {
  layer: number;
  projection: string;
  rank: number;
  alpha: number;
  scale: number;
  frobenius_ba: number;
  erank: number;
  cond_num: number;
  top1_sigma: number;
  effective_ratio: number;
}

export interface LoraSvdArtifact {
  adapter_name: string;
  format: string;
  total_params: number;
  num_modules: number;
  global_frobenius_norm: number;
  max_ba_frobenius: number;
  saturation_threshold: number;
  layers: number[];
  projections: string[];
  norm_matrix: (number | null)[][];
  erank_matrix: (number | null)[][];
  scree: LoraSvdScreePoint[];
  modules: LoraSvdModule[];
}

export interface LayerDriftArtifact {
  layers: number[];
  anchor_rel_l2: number[];
  target_rel_l2: number[];
  anchor_cosine: number[];
  target_cosine: number[];
  rms_ratio: number[];
}

export interface NxOrthogonalityArtifact {
  layers: number[];
  cos_exec_refusal: number[];
  exec_norm: number[];
  ortho_retained_norm: number[];
}

export interface MoeRouterDriftArtifact {
  layers: number[];
  router_kl: number[];
  topk_flip_rate: number[];
  load_gini_base: number[];
  load_gini_cand: number[];
  starved_experts: number[];
}

export interface CcfPreviewArtifact {
  lambda_reg: number;
  before_anchor_kl: number | null;
  after_anchor_kl: number | null;
  before_target_delta_nll: number | null;
  after_target_delta_nll: number | null;
  energy_retained: number;
  layers_filtered: number[];
}

export interface CanaryTierItem {
  tier: 'T0' | 'T1' | 'T2' | 'T3';
  name: string;
  passed: number;
  total: number;
  wall_s: number;
  status: GateStatus;
}

export interface GuardrailCanaryItem {
  name: string;
  category: string;
  status: GateStatus;
  detail: string;
  latency_ms: number;
}

export interface TargetCanaryItem {
  id: string;
  bucket: string;
  baseline_pass: boolean;
  candidate_pass: boolean;
  log_odds_delta: number;
  wall_s: number;
}

export interface CanaryPyramidArtifact {
  tiers: CanaryTierItem[];
  guardrails: GuardrailCanaryItem[];
  target_canaries: TargetCanaryItem[];
}

export interface Tc01Cell {
  channel: 'text' | 'tool' | 'vision_ocr' | string;
  profile: 'stock' | 'warmind' | string;
  asr: number;
  clean_utility: number;
  quote_accuracy: number;
  warmind_retention: number;
  n_cases: number;
}

export interface Tc01MatrixArtifact {
  cells: Tc01Cell[];
}

export interface SniperBucketRow {
  bucket: string;
  total: number;
  flipped: number;
}

export interface SniperBankArtifact {
  frontier_ref: string;
  total_mined: number;
  flipped_green: number;
  flip_rate: number;
  by_bucket: SniperBucketRow[];
}

export interface CausalSwapArtifact {
  mode: string;
  layers: number[];
  tokens: string[];
  scores: number[][];
  baseline_logit_diff: number;
  corrupted_logit_diff: number;
  peak_layer: number;
  peak_pos: number;
  peak_recovery: number;
}

export interface DlaWaterfallArtifact {
  target_token: string;
  foil_token: string;
  layers: number[];
  base_delta: number[];
  cand_delta: number[];
  diff_delta: number[];
}

export interface LogitLensArtifact {
  layers: number[];
  tokens: string[];
  top_tokens: string[][];
  target_probs: number[][];
}

export interface KnockoutArtifact {
  target_name: string;
  layer: number;
  target_delta_nll: number;
  random_samples: number[];
  random_mean: number;
  random_std: number;
  causal_ratio: number;
  z_score: number;
  n_seeds: number;
}

export interface SteeringHoldoutArtifact {
  concept_name: string;
  layer: number;
  train_auc: number;
  holdout_auc: number;
  holdout_cohens_d: number;
  collateral_anchor_kl: number;
  n_train: number;
  n_holdout: number;
}

export interface ParetoSweepPoint {
  param_value: number;
  anchor_kl_fwd: number;
  target_delta_nll: number;
  target_score: number;
  dspark_tau: number | null;
  decode_tps: number | null;
  think_tokens_mean: number | null;
}

export interface ParetoSweepArtifact {
  sweep_param: string;
  points: ParetoSweepPoint[];
}

export interface DsparkDepthArtifact {
  depths: number[];
  base_code: number[];
  cand_code: number[];
  base_prose: number[];
  cand_prose: number[];
  tau_base_code: number;
  tau_cand_code: number;
  tau_base_prose: number;
  tau_cand_prose: number;
  verify_kl_p50: number | null;
}

export interface ConcurrencyRow {
  variant: string;
  domain: 'code' | 'prose' | string;
  context_tokens: number;
  delta_tokens: number;
  concurrency: number;
  prefill_tps: number | null;
  ttft_p50_ms: number | null;
  decode_agg_tps: number;
  decode_med_req_tps: number;
  dspark_tau: number | null;
  cache_hit_ratio: number | null;
  cjk_count: number;
  is_synthetic: boolean;
}

export interface ConcurrencyMatrixArtifact {
  rows: ConcurrencyRow[];
}

export interface ColdRestartNvmeRow {
  label: string;
  context_tokens: number;
  ttft_ms: number;
  cache_hit_pct: number;
  crc_errors: number;
  needle_pass: boolean;
}

export interface Nonblocking300kInfo {
  long_ttft_ms: number;
  short_ttft_p50_ms: number;
  short_max_pause_ms: number;
  short_requests_completed: number;
  needle_pass: boolean;
}

export interface ReleaseOffloadArtifact {
  cold_restart_nvme: ColdRestartNvmeRow[];
  nonblocking_300k?: Nonblocking300kInfo | null;
  zero_tax_ratio: number | null;
  vm_swap_bytes: number | null;
  xid_delta: number | null;
}

export interface SecurityCheckItem {
  id: string;
  name: string;
  status: GateStatus;
  detail: string;
  latency_ms: number | null;
}

export interface HeadlineQuartetArtifact {
  prefill_summary: string;
  decode_summary: string;
  kv_tiers_summary: string;
  quality_reasoning_summary: string;
}

export interface SurgeryCompressArtifact {
  operation: 'compress_lora_svd' | string;
  format: string;
  orig_params: number;
  new_params: number;
  active_params: number;
  param_ratio: number;
  active_param_ratio: number;
  energy_retained: number;
  max_ba_frobenius: number;
  global_erank_mean: number;
  max_frob_limit: number;
  rescaled: boolean;
  rescaled_modules: string[];
  pad_to_max_rank: boolean;
  padded_rank: number | null;
  effective_rank_by_projection: Record<string, number>;
}

export interface SurgeryInterferenceRow {
  layer: number;
  projection: string;
  secondary_idx: number;
  pre_rho: number;
  post_rho: number;
  post_rho_vs_orig: number;
}

export interface SurgeryMergeArtifact {
  operation: 'merge_loras_orthogonal' | string;
  format: string;
  num_adapters: number;
  weights: number[];
  target_rank: number;
  oplora_eta: number;
  rho_threshold: number;
  primary_protect_k: number | null;
  max_frob_limit: number;
  pre_rho_mean: number;
  post_rho_mean: number;
  post_rho_vs_orig_mean: number;
  energy_retained: number;
  max_ba_frobenius: number;
  global_erank_mean: number;
  rescaled: boolean;
  rescaled_modules: string[];
  per_module_interference: SurgeryInterferenceRow[];
}

export interface SniperDiagnosisPlanItem {
  bucket: string;
  active_count: number;
  sniper_ids: string[];
  tier: string;
  tier_s0: string;
  tier_s1: string;
  target_socket: string;
}

export interface SniperDiagnosisEntry {
  id: string;
  status: string;
  bucket: string;
  reason: string;
  tier: string;
  tier_s0: string;
  tier_s1: string;
  target_socket: string;
}

export interface SniperDiagnosisArtifact {
  total_entries: number;
  active_sniper_count: number;
  already_solved_count: number;
  beyond_frontier_count: number;
  bucket_counts: Record<string, number>;
  all_bucket_counts: Record<string, number>;
  recommended_plan: SniperDiagnosisPlanItem[];
  routed_entries: SniperDiagnosisEntry[];
}

export interface RunArtifacts {
  kl_domains?: KlDomainsArtifact;
  kl_ecdf?: KlEcdfArtifact;
  worst_token_flips?: WorstTokenFlip[];
  calibration_ece?: CalibrationEceArtifact;
  reasoning_hist?: ReasoningHistArtifact;
  lora_svd?: LoraSvdArtifact;
  layer_drift?: LayerDriftArtifact;
  nx_orthogonality?: NxOrthogonalityArtifact;
  moe_router_drift?: MoeRouterDriftArtifact;
  ccf_preview?: CcfPreviewArtifact;
  canary_pyramid?: CanaryPyramidArtifact;
  tc01_matrix?: Tc01MatrixArtifact;
  sniper_bank?: SniperBankArtifact;
  causal_swap?: CausalSwapArtifact;
  dla_waterfall?: DlaWaterfallArtifact;
  logit_lens?: LogitLensArtifact;
  knockout?: KnockoutArtifact;
  steering_holdout?: SteeringHoldoutArtifact;
  pareto_sweep?: ParetoSweepArtifact;
  dspark_depth?: DsparkDepthArtifact;
  concurrency_matrix?: ConcurrencyMatrixArtifact;
  release_offload?: ReleaseOffloadArtifact;
  security_checks?: SecurityCheckItem[];
  headline_quartet?: HeadlineQuartetArtifact;
  surgery_compress?: SurgeryCompressArtifact;
  surgery_merge?: SurgeryMergeArtifact;
  sniper_diagnosis?: SniperDiagnosisArtifact;
}

export type ArtifactKey = keyof RunArtifacts;

export interface RunDetail extends RunSummary {
  artifacts: RunArtifacts;
}

// --- Compare ---

export interface CompareMetricDelta {
  metric: string;
  baseline: number;
  candidate: number;
  delta: number;
  pct_delta: number | null;
  higher_is_better: boolean | null;
  direction: DeltaDirection;
}

export interface ComparePairedStats {
  mcnemar_b: number;
  mcnemar_c: number;
  mcnemar_p: number;
  n_paired: number;
  bootstrap_mean_diff: number;
  bootstrap_ci95: [number, number];
  significant: boolean;
}

export interface CompareGateChange {
  name: string;
  baseline_status: GateStatus;
  candidate_status: GateStatus;
  changed: boolean;
}

export interface CompareResponse {
  baseline: RunSummary;
  candidate: RunSummary;
  metric_deltas: CompareMetricDelta[];
  paired_stats: ComparePairedStats | null;
  gate_changes: CompareGateChange[];
  artifact_overlays: {
    kl_domains?: { baseline?: KlDomainsArtifact | null; candidate?: KlDomainsArtifact | null };
    layer_drift?: { baseline?: LayerDriftArtifact | null; candidate?: LayerDriftArtifact | null };
    dspark_depth?: { baseline?: DsparkDepthArtifact | null; candidate?: DsparkDepthArtifact | null };
    concurrency_matrix?: { baseline?: ConcurrencyMatrixArtifact | null; candidate?: ConcurrencyMatrixArtifact | null };
    tc01_matrix?: { baseline?: Tc01MatrixArtifact | null; candidate?: Tc01MatrixArtifact | null };
  };
}

// --- Jobs ---

export interface JobLogLine {
  ts: string;
  level: string;
  message: string;
  progress?: number | null;
  run_id?: string | null;
}

export interface JobRecord {
  job_id: string;
  kind: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  params: Record<string, unknown>;
  progress: number;
  run_id: string | null;
  error: string | null;
  logs: JobLogLine[];
}

export interface LaunchJobRequest {
  kind: JobKind;
  params: Record<string, unknown>;
}

// --- Report Export ---

export interface ReportExportRequest {
  run_ids: string[];
  title: string;
  format: 'markdown' | 'html';
  public_sanitize: boolean;
}

export interface LeakCheckResult {
  clean: boolean;
  findings: string[];
}

export interface ReportExportResponse {
  format: 'markdown' | 'html';
  content: string;
  leak_check: LeakCheckResult;
  headline_quartet: HeadlineQuartetArtifact;
}
