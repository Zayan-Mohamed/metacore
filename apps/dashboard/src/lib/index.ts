// API client and websocket stream against services/gateway.
// Requests go through vite's `/api` proxy (vite.config.ts) -> local uvicorn or compose `gateway`.

export interface Module3RunConfig {
  seed: number;
  episodeLen: number;
  budgetPerEpisode: number;
  trainEpisodes: number;
  evalEpisodes: number;
  deliberationCost: number;
  wServe: number;
  wViol: number;
}

export const MODULE3_DEFAULT_CONFIG: Module3RunConfig = {
  seed: 0,
  episodeLen: 80,
  budgetPerEpisode: 45,
  trainEpisodes: 150,
  evalEpisodes: 12,
  deliberationCost: 0.05,
  wServe: 1.0,
  wViol: 2.0,
};

// action_id ties a ProposedControlAction to its GatingDecision — see M3_TO_M4_CONTRACT.md.
export interface ProposedControlAction {
  action_id: string;
  origin: "SYSTEM1" | "SYSTEM2";
  breakers: Array<{ edge_id: string; closed: boolean }>;
  load_shed: Array<{ node_id: string; shed_fraction: number; priority_tier: number }>;
  dispatch: Array<{ node_id: string; p_kw: number; q_kvar: number }>;
  rationale: string;
  schema_version: string;
  message_type: "ProposedControlAction";
}

export interface GatingDecision {
  action_id: string;
  chosen: "SYSTEM1" | "SYSTEM2";
  epistemic_at_decision: number;
  expected_survival_benefit: number;
  deliberation_cost: number;
  latency_ms: number;
  budget_exhausted_fallback: boolean;
  schema_version: string;
  message_type: "GatingDecision";
  timestamp: number;
}

export type Module3Record = ProposedControlAction | GatingDecision;

// Not part of the M3->M4 wire contract (M3_TO_M4_CONTRACT.md) -- this is the M2 input
// state and grid-twin verdict that produced each decision, added purely for the dashboard.
// See serve/demo.py's `context` list.
export interface Module3DecisionContext {
  action_id: string;
  severity: string;
  trigger_reason: "none" | "value" | "sensing" | "both";
  epistemic_uncertainty: number;
  observed_fraction: number;
  competence_drop: boolean;
  reward: number;
  verdict: "APPROVE" | "REJECT";
  /** priority-weighted share of load served after this action, 0..1 */
  served_fraction: number;
  /** buses the grid twin flagged (empty when approved) */
  violating_buses: string[];
}

export interface Module3RunResult {
  reward: {
    always_s1: number;
    always_s2: number;
    threshold: number;
    breaker_rule: number;
    oracle: number;
    trained_policy: number;
  };
  avg_deliberation_cost: { always_s2: number; threshold: number; trained_policy: number };
  escalation_by_severity: Record<string, number>;
  monotonic_nondecreasing: boolean;
  escalation_by_trigger_reason: Record<string, number>;
  decisions: Module3Record[];
  decision_context: Module3DecisionContext[];
  notes?: string[];
}

export class Module3RunError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "Module3RunError";
  }
}

function toRequestBody(cfg: Module3RunConfig) {
  return {
    seed: cfg.seed,
    episode_len: cfg.episodeLen,
    budget_per_episode: cfg.budgetPerEpisode,
    train_episodes: cfg.trainEpisodes,
    eval_episodes: cfg.evalEpisodes,
    deliberation_cost: cfg.deliberationCost,
    w_serve: cfg.wServe,
    w_viol: cfg.wViol,
  };
}

export async function runModule3(cfg: Module3RunConfig): Promise<Module3RunResult> {
  return postModule3("/api/module3/run", toRequestBody(cfg));
}

export interface ObservationField {
  index: number;
  name: string;
  source: "M1" | "M2" | "env" | string;
  meaning: string;
  value: number;
}

export interface Module3GenerateResult {
  step_index: number;
  episode_len: number;
  observation: ObservationField[];
  raw: {
    epistemic_uncertainty: number;
    trigger_reason: "none" | "value" | "sensing" | "both";
    observed_fraction: number;
    competence_drop: boolean;
    severity: string;
    max_node_vulnerability: number;
    top_at_risk_nodes?: string[];
    [key: string]: unknown;
  };
  seed_used: number;
}

export interface Module3ProcessResult {
  chosen: "SYSTEM1" | "SYSTEM2";
  requested: "SYSTEM1" | "SYSTEM2";
  budget_exhausted_fallback: boolean;
  action_probs: { SYSTEM1: number; SYSTEM2: number };
  epistemic_at_decision: number;
  deliberation_cost: number;
  plan: ProposedControlAction;
  observation: ObservationField[];
  raw: Module3GenerateResult["raw"];
  /** what the grid twin made of the chosen action (surrogate, not the real M4) */
  twin?: {
    approved: boolean;
    violating_buses: string[];
    served_fraction: number;
    reward: number;
    source: string;
  };
}

export async function generateModule3Situation(): Promise<Module3GenerateResult> {
  return postModule3("/api/module3/generate");
}

export async function processModule3Gate(): Promise<Module3ProcessResult> {
  return postModule3("/api/module3/process");
}

// ---------------------------------------------------------------- Module 3 cyclone lab
// One user-defined storm played through a trained gate and the baselines
// (services/learned/module3_metapolicy/src/module3/serve/storm.py via gateway /api/module3/storm).

export const STORM_KNOBS = [
  "peak_wind_kmh",
  "peak_frac",
  "width_frac",
  "trip_scale",
  "comms_rate",
  "diesel_loss_prob",
  "grid_loss_prob",
] as const;
export type StormKnob = (typeof STORM_KNOBS)[number];

export type StormParams = Record<StormKnob, number> & { ood: boolean };

export interface StormPresets {
  ranges: Record<StormKnob, [number, number]>;
  default: StormParams;
  presets: Record<string, StormParams>;
  note: string;
}

export interface StormRequest {
  preset?: string | null;
  random?: boolean;
  params?: Partial<StormParams>;
  seed: number;
  gate_seed: number;
}

// The control action the chosen path proposed (M3 -> M4 ProposedControlAction shape).
export interface StormPlan {
  origin: string;
  load_shed: Array<{ node_id: string; shed_fraction: number; priority_tier: number }>;
  dispatch: Array<{ node_id: string; p_kw: number }>;
  breakers: Array<{ edge_id: string; closed: boolean }>;
  rationale: string;
}

export interface StormObsField {
  index: number;
  name: string;
  source: string;
  meaning: string;
}

export interface StormStep {
  t: number;
  wind_kmh: number;
  stage: string;
  tripped: number;
  grid_lost: boolean;
  comms_up: boolean;
  u: number;
  trigger: string;
  p_s2: number | null;
  action: 0 | 1;
  requested: 0 | 1;
  budget_fallback: boolean;
  reward: number;
  served: number;
  approved: boolean;
  violations: number;
  obs: number[];
  plan: StormPlan;
}

export interface StormSummary {
  return: number;
  s2_rate: number;
  served_fraction: number;
  reject_rate: number;
}

export interface StormResult {
  params: StormParams;
  seed: number;
  gate_seed: number;
  episode_len: number;
  obs_fields: StormObsField[];
  gate: StormSummary & { steps: StormStep[] };
  baselines: Record<string, StormSummary>;
  notes: string[];
}

export async function fetchStormPresets(): Promise<StormPresets> {
  const res = await fetch("/api/module3/storm/presets");
  if (!res.ok) {
    throw new Module3RunError(`Failed to fetch storm presets (HTTP ${res.status})`, res.status);
  }
  return (await res.json()) as StormPresets;
}

export async function runStorm(req: StormRequest): Promise<StormResult> {
  return postModule3("/api/module3/storm", req);
}

// How many times the gate switched between System 1 and System 2 during the storm.
export function countSwitches(steps: StormStep[]): number {
  let n = 0;
  for (let i = 1; i < steps.length; i++) if (steps[i].action !== steps[i - 1].action) n++;
  return n;
}

// Shared POST + FastAPI error unwrapping. `detail` is a string for our own HTTPExceptions
// and an array of {msg} for pydantic validation errors.
async function postJson<T>(
  url: string,
  body: unknown,
  makeError: (detail: string, status: number) => Error,
): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    const payload = await res.json().catch(() => null);
    const detail =
      typeof payload?.detail === "string"
        ? payload.detail
        : Array.isArray(payload?.detail)
          ? payload.detail.map((d: { msg?: string }) => d.msg).join("; ")
          : `request failed with status ${res.status}`;
    throw makeError(detail, res.status);
  }
  return (await res.json()) as T;
}

async function postModule3<T>(url: string, body?: unknown): Promise<T> {
  return postJson<T>(url, body, (detail, status) => new Module3RunError(detail, status));
}

// ---------------------------------------------------------------- Module 2
// Scores one situation against the trained EDL engine via
// services/learned/module2_auq_engine/infer_one.py (gateway routers/module2.py).

export class Module2RunError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "Module2RunError";
  }
}

export type Module2Head = "synthetic" | "real";

export interface Module2RunResult {
  /**
   * Which trained head produced these numbers. The two are fitted on different
   * distributions against different targets, so their values are NOT comparable — a
   * synthetic u of 0.05 and a real u of 0.05 do not mean the same thing. The UI must
   * always show this.
   */
  head: Module2Head;
  /** "edl.onnx" or "edl_real.onnx". */
  artifact: string;
  /**
   * Set only by the real head: its 3-class label is discretised from M1's constructed
   * vulnerability proxy, not an observed safety class. Show it wherever its numbers show.
   */
  label_disclosure?: string | null;
  /** Plain epistemic vacuity u = K/S, quality-blind. */
  u: number;
  /** Quality-aware u' — what M3 actually gates on. */
  u_q: number;
  /** Total evidence mass S = K + Σe. */
  evidence: number;
  observed_fraction: number;
  trigger: boolean;
  reason: "none" | "value" | "sensing" | "both";
  latency_ms: number;
  /**
   * null on the real head, and deliberately not faked: the baselines are fitted on the
   * SYNTHETIC distribution, so showing them beside a real-head u would invite exactly
   * the comparison the head field exists to prevent.
   */
  baselines: { softmax: number; mc_dropout: number; edl: number } | null;
  /** "onnx" when the exported graph ran, "torch" when it fell back to the head. */
  backend: string;
  /** Calibrated value-axis threshold the trigger compared u against. */
  value_threshold: number;
  /**
   * Empty when the input was clean. Non-empty means the engine repaired unusable input
   * (truncated vector, NaN, bad mask) and forced the trigger, rather than raising —
   * u_q is pinned to 1 in that case. See module2/sanitize.py.
   */
  input_problems?: string[];
}

/**
 * Synthetic path — the novelty/quality sliders. `observedFraction` is taken as given
 * because a manufactured state has no QualityMask behind it.
 */
export async function runModule2(
  novelty: number,
  observedFraction: number,
): Promise<Module2RunResult> {
  return postJson<Module2RunResult>(
    "/api/module2/run",
    { novelty, observed_fraction: observedFraction },
    (detail, status) => new Module2RunError(detail, status),
  );
}

/**
 * Contract path — one real M1 state vector in.
 *
 * `features` is the pinned 28-feature `node_features` row and `qualityMask` its matching
 * per-feature flags; both come straight off `assembleModule1State`. The sensing fraction
 * is DERIVED from the mask server-side, so it is not a parameter here — passing one would
 * let the caller claim a data quality the mask does not support.
 */
export async function runModule2State(
  features: number[],
  qualityMask: QualityFlag[],
  head: Module2Head = "synthetic",
): Promise<Module2RunResult> {
  return postJson<Module2RunResult>(
    "/api/module2/run",
    { features, quality_mask: qualityMask, head },
    (detail, status) => new Module2RunError(detail, status),
  );
}

export interface Module2WarmResult {
  head: Module2Head;
  artifact: string;
  ready: boolean;
  warm_ms: number;
  value_threshold: number;
  label_disclosure: string;
}

/**
 * Prime the real head so the first toggle in a live demo is not the call that pays.
 * ~190 ms: its threshold is calibrated at train time, so there is no fixture to build.
 */
export async function warmModule2Real(): Promise<Module2WarmResult> {
  return postJson<Module2WarmResult>(
    "/api/module2/warm",
    {},
    (detail, status) => new Module2RunError(detail, status),
  );
}

// ---------------------------------------------------------------- Module 1
// Assembles one state vector from the offline calibration artifacts via
// services/learned/module1_state_forecasting/src/module1/assemble.py
// (gateway routers/module1.py). Standard-library + NumPy, no ML stack.

export class Module1RunError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "Module1RunError";
  }
}

export type Module1Scenario = "normal" | "cyclone" | "blackout";
export type QualityFlag = "QUALITY_OBSERVED" | "QUALITY_INTERPOLATED" | "QUALITY_MISSING";

export interface Module1AssembleResult {
  island: string;
  island_name: string;
  scenario: Module1Scenario;
  /** ScenarioRef id — a scenario_library window id, or a derived nominal/pmin tag. */
  scenario_id: string;
  timestamp_lst: string;
  out_of_distribution: boolean;
  degraded: boolean;
  schema_version: string;
  embedding_dim: number;
  /** Always false today — the learned ST-GNN encoder does not exist yet. */
  has_embedding: boolean;
  node_count: number;
  node_names: string[];
  feature_names: string[];
  /** [node_count x 28], row-major. The dashboard renders node_features[0] (the bus). */
  node_features: number[][];
  /** One Quality per feature, parallel to feature_names. */
  quality_mask: QualityFlag[];
  observed_fraction: number;
  /** "real" when data/ is present, "synthetic" when it fell back to .synthetic/. */
  data_source: "real" | "synthetic";
  generated_ms: number;
}

export async function assembleModule1(
  island: string,
  scenario: Module1Scenario,
  timestamp?: string,
): Promise<Module1AssembleResult> {
  return postJson<Module1AssembleResult>(
    "/api/module1/assemble",
    { island, scenario, timestamp: timestamp ?? null },
    (detail, status) => new Module1RunError(detail, status),
  );
}

export type Module1Weighting = "equal" | "hazard_heavy" | "stress_heavy";

export interface Module1ForecastNode {
  id: string;
  island: string;
  asset: string;
  /** Constructed vulnerability score at the chosen hour. */
  current: number;
  /** The 24 hours up to and including the chosen hour. */
  history: number[];
  /** ST-GNN v0.1, t+1 .. t+6. */
  forecast: number[];
  persistence: number[];
  /** The score those hours actually reached; null past the end of the record. */
  target: number[] | null;
  components: { hazard: number; fragility: number; stress: number };
  /** The 64-d node embedding the M1 -> M2 contract reserves. */
  embedding: number[];
}

export interface Module1ForecastResult {
  timestamp_lst: string;
  /** "test" is held out; "train" is a replay of data the model was fitted on. */
  split: "train" | "val" | "test" | "none";
  weighting: Module1Weighting;
  weights: { hazard: number; fragility: number; stress: number };
  variant: string;
  horizon_h: number;
  history_h: number;
  /** High-vulnerability threshold: 95th percentile of training scores. */
  tau: number;
  embedding_dim: number;
  has_embedding: boolean;
  ranking_t1: string[];
  above_tau_t1: string[];
  latency_ms: number;
  data_source: "real" | "synthetic";
  /** Quality of the vulnerability score itself (a constructed proxy). */
  quality: string;
  /** M1 -> M2 contract fields, identical to /assemble's: node_features[i] belongs to nodes[i]. */
  schema_version: string;
  feature_names: string[];
  node_features: number[][];
  quality_mask: QualityFlag[];
  observed_fraction: number;
  nodes: Module1ForecastNode[];
  /** Held-out test quarter. lstm_1d_residual is the fair baseline (same residual head as ST-GNN). */
  test_summary: Record<
    "stgnn" | "persistence" | "lstm_1d" | "lstm_1d_residual",
    { rmse_mean: number; onset_recall: number; mase: number; ditwah_rmse: number }
  > | null;
  generated_ms: number;
}

// Runs the trained ST-GNN v0.1 via module1.infer.forecast (gateway routers/module1.py).
// 503 means no checkpoint has been trained on this machine; the detail names the command.
export async function forecastModule1(
  timestamp: string,
  weighting: Module1Weighting,
): Promise<Module1ForecastResult> {
  return postJson<Module1ForecastResult>(
    "/api/module1/forecast",
    { timestamp, weighting },
    (detail, status) => new Module1RunError(detail, status),
  );
}

// Pairs each ProposedControlAction with its GatingDecision (and M2 input / M4 verdict
// context, when present) by action_id, in emission order.
export interface Module3DecisionRow {
  actionId: string;
  action: ProposedControlAction;
  decision: GatingDecision;
  context?: Module3DecisionContext;
}

export function pairModule3Decisions(
  records: Module3Record[],
  context: Module3DecisionContext[] = [],
): Module3DecisionRow[] {
  const byId = new Map<string, Partial<Module3DecisionRow>>();
  for (const rec of records) {
    const entry = byId.get(rec.action_id) ?? { actionId: rec.action_id };
    if (rec.message_type === "ProposedControlAction") entry.action = rec;
    else entry.decision = rec;
    byId.set(rec.action_id, entry);
  }
  const contextById = new Map(context.map((c) => [c.action_id, c]));
  const rows: Module3DecisionRow[] = [];
  for (const entry of byId.values()) {
    if (entry.action && entry.decision) {
      rows.push({
        actionId: entry.actionId!,
        action: entry.action,
        decision: entry.decision,
        context: contextById.get(entry.actionId!),
      });
    }
  }
  return rows;
}

// Module 4: Risk-Certified Verification & Grounded Causal Translation
// Gateway routers/module4.py. A verdict is Check A (the action on the recorded hour) and, in
// "certified" mode, Check B (688 seeded scenarios of the next six hours) with its certificate.

export type Module4Decision = "DECISION_APPROVE" | "DECISION_REJECT" | "DECISION_UNVERIFIED";

export interface ViolationDTO {
  type:
    | "VIOLATION_TYPE_UNSPECIFIED"
    | "VIOLATION_TYPE_UNDERVOLTAGE"
    | "VIOLATION_TYPE_OVERVOLTAGE"
    | "VIOLATION_TYPE_THERMAL_OVERLOAD"
    | "VIOLATION_TYPE_NON_CONVERGENCE"
    | "VIOLATION_TYPE_MALFORMED_ACTION"
    | "VIOLATION_TYPE_GENERATION_INADEQUATE";
  element_id: string;
  limit: number;
  measured: number;
  margin_fraction: number;
  attributed_component: string;
}

export interface CausalLogDTO {
  action_id: string;
  text: string;
  grounded_entities: string[];
  generator: string;
  grounded: boolean;
  ungrounded: string[];
}

export interface GridBusState {
  bus_name: string;
  island: string;
  voltage_pu: number;
  status: "SAFE" | "UNDERVOLTAGE" | "OVERVOLTAGE";
}

export interface GridLineState {
  line_name: string;
  current_amps: number;
  norm_amps: number;
  margin_fraction: number;
  is_closed: boolean;
  status: "NORMAL" | "OVERLOAD" | "TRIPPED";
}

export interface IslandAdequacy {
  island: string;
  station: string;
  demand_kva: number;
  capacity_kva: number;
  status: "ADEQUATE" | "INADEQUATE";
}

export interface RiskCertificate {
  decision: Module4Decision;
  n_scenarios: number;
  n_max: number;
  n_failures: number;
  lower_bound: number;
  upper_bound: number;
  epsilon: number;
  confidence: number;
  stopped_early: boolean;
  horizon_h: number;
  limit_profile: string;
  calibration_version: string;
  calibration_sha256: string;
  seed: number;
  timestamp: string;
  situation: { hour?: number; season?: string; hazard?: string };
  band: { key?: string; n?: number; q_up?: number; q_down?: number };
  pid: null | ({ enabled: boolean; storm: boolean } & Partial<{
    p_offset: number;
    i_term: number;
    d_term: number;
    extra: number;
    updates: number;
    recent_misses: number;
    recent_windows: number;
  }>);
  corner_top_safe: boolean | null;
  corner_bottom_safe: boolean | null;
  failures_by_island: Record<string, number>;
  failing_elements: Record<string, number>;
  notes: string[];
}

export interface RiskAttribution {
  player: string;
  island: string;
  buses: string[];
  share: number;
  fraction_of_risk: number;
  alone: number;
}

export interface Module4VerifyResult {
  action_id: string;
  decision: Module4Decision;
  check_a_decision: Module4Decision;
  mode: Module4Mode;
  hour: string;
  profile: string;
  v_min_pu: number;
  v_max_pu: number;
  snapshot_source: string;
  solve_latency_ms: number;
  violations: ViolationDTO[];
  unverified_reasons: string[];
  rejection_severity: number;
  certificate: RiskCertificate | null;
  attribution: RiskAttribution[];
  causal_log: CausalLogDTO;
  buses: GridBusState[];
  lines: GridLineState[];
  adequacy: IslandAdequacy[];
}

export type Module4Mode = "certified" | "plain";
export type Module4PidMode = "auto" | "on" | "off";

export interface Module4ActionPayload {
  action_id: string;
  origin: "SYSTEM1" | "SYSTEM2";
  rationale: string;
  breakers: Array<{ edge_id: string; closed: boolean }>;
  load_shed: Array<{ node_id: string; shed_fraction: number; priority_tier: number }>;
  dispatch: Array<{ node_id: string; p_kw: number; q_kvar: number }>;
  hour: string;
  outages: string[];
}

export interface Module4Preset {
  title: string;
  description: string;
  expected: Record<Module4Mode, Module4Decision>;
  payload: Module4ActionPayload;
}

export interface Module4Hour {
  timestamp: string;
  title: string;
  description: string;
}

export interface Module4Profile {
  profile_id: string;
  version: number;
  title: string;
  v_min_pu: number;
  v_max_pu: number;
  statistic: string;
  source: string;
  note: string;
}

export interface Module4VerifyRequest extends Module4ActionPayload {
  profile: string;
  mode: Module4Mode;
  pid: Module4PidMode;
}

export class Module4RunError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "Module4RunError";
  }
}

async function getModule4<T>(path: string): Promise<T> {
  const res = await fetch(`/api/module4/${path}`);
  if (!res.ok) {
    throw new Module4RunError(`Failed to fetch ${path} (HTTP ${res.status})`, res.status);
  }
  return (await res.json()) as T;
}

export const fetchModule4Presets = () => getModule4<Record<string, Module4Preset>>("presets");
export const fetchModule4Hours = () => getModule4<Record<string, Module4Hour>>("hours");
export const fetchModule4Profiles = () => getModule4<Record<string, Module4Profile>>("profiles");

export async function runModule4Verify(
  request: Module4VerifyRequest,
): Promise<Module4VerifyResult> {
  return postJson<Module4VerifyResult>(
    "/api/module4/verify",
    request,
    (detail, status) => new Module4RunError(detail, status),
  );
}

// ---------------------------------------------------------------- Module 1 monitoring pages
// Data health, Grid and Model graph. All read-only GETs against
// gateway routers/module1.py, except the grid snapshot, which is a POST like /forecast.

async function getJson<T>(url: string, makeError: (detail: string, status: number) => Error): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    const payload = await res.json().catch(() => null);
    const detail = typeof payload?.detail === "string" ? payload.detail : `request failed with status ${res.status}`;
    throw makeError(detail, res.status);
  }
  return (await res.json()) as T;
}

const m1Error = (detail: string, status: number) => new Module1RunError(detail, status);

export type Quality = "QUALITY_OBSERVED" | "QUALITY_INTERPOLATED" | "QUALITY_STALE" | "QUALITY_MISSING";

export interface FileInfo {
  path: string;
  present: boolean;
  bytes?: number;
  files?: number;
  modified?: string | null;
}

export interface DataGate {
  id: string;
  title: string;
  checks: string;
  status: "pass" | "fail" | "error";
  failures: string[];
  failure_count: number;
  error: string | null;
  duration_ms: number;
  inputs: FileInfo[];
}

export interface WeatherFacts {
  source: string;
  model: string | null;
  range: [string, string];
  hours_per_site: number;
  missing_values: Record<string, number>;
  sites: number;
  distinct_series: Record<string, number>;
  cells_to_sites: Record<string, string[]>;
}

export interface SourceComparisonVar {
  corr_same_hour: number;
  corr_best: number;
  best_lag_h: number;
  mean_open_meteo: number;
  mean_nasa_power: number;
}

export interface Module1DataHealth {
  generated_at: string;
  summary: { gates: number; passed: number; failed: number };
  gates: DataGate[];
  ledger: { rows: number; systems: string[]; years: string[]; months_per_system: number;
    raw_workbook_on_this_machine: boolean; governance: string };
  weather: Record<"nasa_power" | "open_meteo", WeatherFacts>;
  load: { quality: Quality; islands: Record<string, { peak_kw: number; mean_kw: number; load_factor: number }> };
  scenarios: {
    counts: Record<string, number>;
    rule: Record<string, unknown>;
    out_of_distribution: { scenario_id: string; island: string; plant: string; start_month: string; end_month: string }[];
  };
  features: { total: number; by_quality: Record<string, number>; by_group: Record<string, Record<string, number>> };
  source_comparison: {
    note: string;
    islands: Record<string, Record<string, SourceComparisonVar> & {
      annual_rain_mm: { open_meteo: [number, number]; nasa_power: [number, number] } }>;
  };
  generated_ms: number;
}

export function fetchModule1DataHealth(): Promise<Module1DataHealth> {
  return getJson<Module1DataHealth>("/api/module1/data-health", m1Error);
}

export interface Module1GraphNode {
  id: string;
  island: string;
  asset: string;
  degree: number;
  neighbours: string[];
  self_weight: number;
  neighbour_weight: number;
  exposure: number;
}

export interface Module1Ablation {
  rmse: Record<"stgnn" | "graph_free" | "time_free" | "no_weather" | "lstm_1d_residual", number>;
  graph_gain_pct: number;
  temporal_gain_pct: number;
  weather_gain_pct: number;
  params: number | null;
}

export interface Module1Graph {
  nodes: Module1GraphNode[];
  edges: [string, string][];
  a_hat: number[][];
  rule: string;
  layer: string;
  ablations: Record<string, Record<Module1Weighting, Module1Ablation>>;
}

export function fetchModule1Graph(): Promise<Module1Graph> {
  return getJson<Module1Graph>("/api/module1/graph", m1Error);
}

export interface TopologyBus {
  node_id: string; island: string; asset_type: string; nominal_kv: number; critical_load: boolean;
  role?: string; x_offset: number; y_offset: number;
}
export interface TopologyLine {
  edge_id: string; from_node: string; to_node: string; length_km: number; ampacity_a: number;
  circuits?: number; provenance: string; note?: string;
}
export interface TopologyAsset {
  element: string; bus: string; island: string; asset_type: string; rating_kva: number;
  in_service: boolean; grid_forming: boolean; provenance: string; note?: string;
}
export interface Module1Topology {
  topology_id: string;
  schema_version: unknown;
  base_kv: number;
  buses: TopologyBus[];
  lines: TopologyLine[];
  assets: TopologyAsset[];
  loads: { element: string; bus: string; island: string; base_kw: number; base_kvar: number }[];
  assumptions: unknown;
  governance?: unknown;
}

export interface SnapshotNodeState {
  node_id: string;
  voltage_pu: number | null;
  p_kw: number | null;
  q_kvar: number | null;
  soc_fraction: number | null;
  quality: Record<string, Quality>;
}
export interface Module1Snapshot {
  topology_id: string;
  timestamp_lst: string;
  update_period_s: number;
  node_states: SnapshotNodeState[];
  assets_out_of_service: string[];
  hybrid_plant_down: boolean;
  data_source: string;
}

export function fetchModule1Topology(): Promise<Module1Topology> {
  return getJson<Module1Topology>("/api/module1/topology", m1Error);
}

export function snapshotModule1(timestamp: string): Promise<Module1Snapshot> {
  return postJson<Module1Snapshot>("/api/module1/snapshot", { timestamp }, m1Error);
}

// ---------------------------------------------------------------- live system (control room)
// What the hourly pipeline stored (gateway routers/live.py). Read-only.

export interface LiveNode {
  id: string;
  island: string;
  asset: string;
  history: number[];
  current: number;
  forecast: Record<"stgnn" | "lstm_1d_residual" | "persistence", number[]>;
  components_now: Record<"hazard" | "fragility" | "stress", number>;
}

export interface LiveIsland {
  hours: string[];
  load_kw: number[];
  installed_kva: number;
  wind_50m_ms: number[];
  precip_mm_hr: number[];
  ghi_wh_m2: number[];
  temp_2m_c: number[];
}

export interface LiveGridHour {
  hour: string;
  lead_h: number;
  hazard_level: number;
  decision: string;
  violations: { type: string; element_id: string; limit: number; measured: number }[];
  unverified_reasons: string[];
  certificate: { upper_bound: number; n_failures: number; n_scenarios: number; notes?: string[] } | null;
  verify_ms: number;
  buses: { bus: string; voltage_pu: number; status: string }[];
  lines: { line: string; amps: number; rating_amps: number; loading_pct: number | null; in_service: boolean }[];
  adequacy: { island: string; station: string; demand_kva: number; capacity_kva: number }[];
  assets_out_of_service: string[];
  v_min_pu: number;
  v_max_pu: number;
}

export interface LiveLatest {
  run: { id: number; issued_for: string; started_at: string; finished_at: string | null; status: string;
    stage_ms: Record<string, number>; errors: string[]; runs_stored: number };
  weather_fetch: { fetched_at: string; model: string; endpoint: string; cells: Record<string, number[]> };
  module1: {
    kind: "live"; issued_for: string; horizon_hours: string[]; tau: number; weighting: string;
    models: Record<string, string>; weather_source: string; ledger_year_used: string;
    fragility_carried_forward: boolean; input_sha256: string; latency_ms: number;
    ledger_latest_month?: string; ledger_source?: string;
    nodes: LiveNode[]; islands: Record<string, LiveIsland>; above_tau_t1: string[];
    quality: Record<string, Quality>;
  };
  module2: {
    head: string; class_names: string[]; value_threshold: number; hysteresis_h: number;
    nodes: { node: string; value_u?: number; epistemic_uncertainty: number; competence_drop: boolean; trigger_reason: string;
      state_class: number; class_probabilities: number[]; observed_fraction: number }[];
  } | null;
  module3: {
    connected: boolean; reason: string; owner: string;
    plan?: { origin: string; rationale: string;
      load_shed: { node_id: string; shed_fraction: number }[];
      dispatch: { node_id: string; p_kw: number }[] };
    missing_inputs?: string[];
    grid_check?: { decision: string } | null;
  };
  module4: LiveGridHour[];
  ledger?: {
    latest_month: string | null; source: string | null;
    recent_files: { file: string; received: string; status: string; months_added: string[];
      failures: string[]; notes: string[] }[];
  };
}

export interface LiveHistory {
  runs: { run_id: number; issued_for: string; status: string; current: Record<string, number> | null;
    v_min_pu: number | null; max_line_pct: number | null; decision: string | null }[];
}

export interface LiveScores {
  window_runs: number;
  first_scored_hour: string | null;
  last_scored_hour: string | null;
  hours_scored: number;
  models: Record<string, { n: number; rmse: number | null; by_lead: Record<number, { n: number; rmse: number; mae: number }> }>;
}

export function fetchLive(): Promise<LiveLatest> {
  return getJson<LiveLatest>("/api/live/latest", m1Error);
}
export function fetchLiveHistory(hours: number): Promise<LiveHistory> {
  return getJson<LiveHistory>(`/api/live/history?hours=${hours}`, m1Error);
}
export function fetchLiveScores(hours: number): Promise<LiveScores> {
  return getJson<LiveScores>(`/api/live/scores?hours=${hours}`, m1Error);
}
