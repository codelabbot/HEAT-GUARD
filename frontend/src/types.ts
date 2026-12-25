export interface SafetyFloors {
  stage_1_prob: number;
  stage_2_prob: number;
  stage_3_prob: number;
  core_temp_stage_2_c: number;
  body_temp_sos_c: number;
  hr_resting_sos_bpm: number;
}

export interface HealthResponse {
  status: string;
  framework: string;
  cloud_model: string;
  edge_model: string;
  storage_backend: string;
  auth_enabled: boolean;
  sms_mode: string;
  safety_floors: SafetyFloors;
  patent_status: string;
  patent_note: string;
  disclaimer: string;
}

export interface AlertSummary {
  sfinal: number;
  alpha: number | null;
  cloud_offline: boolean;
  offset: number;
  candidate_stage: number;
  candidate_stage_name: string;
  stage: number;
  stage_name: "NORMAL" | "STAGE_1_CAUTION" | "STAGE_2_HIGH" | "STAGE_3_SOS" | string;
  deadman_active: boolean;
  deadman_remaining_sec: number;
  cancelled: boolean;
  sos_triggered: boolean;
  sos_packet_hex: string | null;
  sos_packet_bytes: number;
}

export interface PredictResponse {
  device_id: string;
  user_id: string;
  cloud_model: string;
  p_edge: number;
  p_cloud: number | null;
  cloud_offline: boolean;
  cloud_error: string | null;
  elevated_risk: number;
  probability: number;
  alert_band: string;
  sms_should_trigger: boolean;
  sms: { status: string; message: string; timestamp_utc: string } | null;
  imputed_features: string[];
  missing_sensor_warning: boolean;
  alert: AlertSummary;
  patent_status: string;
  disclaimer: string;
}

export interface UserStateResponse {
  user_id: string;
  profile: {
    state: string;
    hr_baseline_bpm: number | null;
    body_temp_baseline_c: number | null;
    valid_rest_sec_collected: number;
    calibrated_at_utc: string | null;
  };
  alert_state: {
    current_stage: number;
    current_stage_name: string;
    offset: number;
    deadman_active: boolean;
    sos_sent_for_episode: boolean;
    sos_seq_num: number;
  };
  safety_floors: SafetyFloors;
  feedback_count: number;
  eligible_feedback_count: number;
  disclaimer: string;
}

export interface HistoryEntry {
  id: number;
  user_id: string;
  recorded_at_utc: string;
  source: string;
  data: {
    inputs?: {
      body_temp_c: number;
      ambient_temp_c: number;
      temp_rise_rate_c_per_min: number;
      heart_rate_bpm: number;
      hr_delta_bpm: number;
    };
    imputed?: string[];
    alert?: AlertSummary;
    p_edge?: number;
    p_cloud?: number | null;
    action?: string;
    progress_pct?: number;
    user_feedback?: string | null;
    eligible_for_retrain?: boolean;
  };
}

export interface HistoryResponse {
  user_id: string;
  count: number;
  history: HistoryEntry[];
  disclaimer: string;
}

export interface CalibrateResponse {
  user_id: string;
  state: string;
  action: string;
  progress_pct?: number;
  hr_baseline_bpm?: number;
  body_temp_baseline_c?: number;
  n_clean_samples?: number;
  reason?: string;
  alert_band?: string;
  patent_status: string;
  disclaimer: string;
}

export interface FeedbackResponse {
  id?: number;
  user_id: string;
  logged_at_utc: string;
  eligible_for_retrain: boolean;
  verified_target_label: number | null;
  label_source: string;
  user_feedback: string | null;
  safety_floors_enforced: boolean;
  safety_floors: SafetyFloors;
  disclaimer: string;
}

export interface SosDecodeResponse {
  magic: number;
  version: number;
  gps_valid: boolean;
  fall_detected: boolean;
  cloud_offline: boolean;
  timestamp_s: number;
  latitude: number | null;
  longitude: number | null;
  core_temp_c: number;
  heart_rate_bpm: number;
  sfinal: number;
  stage: number;
  satellites: number;
  battery_pct: number;
  seq_num: number;
  crc16: number;
  crc_valid: boolean;
  patent_status: string;
  disclaimer: string;
}

export interface SimulatorRow {
  record_id: number;
  timestamp: string;
  body_temp_c: number;
  ambient_temp_c: number;
  temp_rise_rate_c_per_min: number;
  heart_rate_bpm: number;
  hr_delta_bpm: number;
  activity_state: string;
  gps_fix: boolean;
  latitude: number;
  longitude: number;
  satellites: number;
  battery_pct: number;
  dataset_label_audit_only: number;
}

export interface ModelInfoResponse {
  selected_best_model: string;
  selection_details: {
    criterion: string;
    top_raw_score_model: string;
    top_raw_score: number;
    fold_score_std_tolerance: number;
    candidates_within_1std: string[];
    selected_model: string;
    per_model: Record<
      string,
      {
        score_mean: number;
        score_std: number;
        brier_mean: number;
        complexity_rank: number;
        model_bytes: number;
        latency_ms_per_sample: number;
        within_1std: boolean;
      }
    >;
  } | null;
  feature_names: string[];
  excluded_columns: string[];
  dev_users: string[];
  test_users: string[];
  dev_rows: number;
  test_rows: number;
  lgbm_available: boolean;
  time_gap_summary: {
    median_min: number;
    pct_le_10_min: number;
    sequence_modeling_viable: boolean;
  } | null;
  cv_results: Record<string, Record<string, number>>;
  test_results: Record<string, Record<string, number>>;
  test_per_user: Record<
    string,
    Array<{
      user_id: string;
      n_rows: number;
      n_pos: number;
      recall: number;
      precision: number;
      f1: number;
      fpr: number;
      fp: number;
      fn: number;
    }>
  >;
  calibration: Record<string, { brier: number; ece_10bin: number }>;
  alert_bands: Record<string, Record<string, number>>;
  exact_shapley: {
    model: string;
    method: string;
    mean_abs: Record<string, number>;
  };
  skin_temp_failure: {
    warning: string;
    model_evaluated: string;
    heldout_offset_simulation: Array<{
      skin_minus_core_offset_c: number;
      recall: number;
      f1: number;
      fpr: number;
      fn: number;
      brier: number;
    }>;
    external_running_probe: Record<
      string,
      {
        mean_p_elevated_all: number;
        mean_p_elevated_km1: number;
        mean_p_elevated_km10: number;
        pct_flagged_elevated: number;
      }
    >;
  } | null;
  secondary_multiclass: Record<
    string,
    {
      cv_acc_mean: number;
      cv_macro_f1_mean: number;
      cv_hs_recall_mean: number;
      test_macro_f1: number;
      test_hs_recall: number;
    }
  >;
  leakage_investigation: {
    feature_exclusion_overlap: string[];
    user_overlap_found: boolean;
    scaler_train_only_verified: boolean;
    explanation: string;
  };
  edge_export: {
    n_parameters: number;
    raw_quantized_bytes: number;
    under_10kb_weights: boolean;
    prediction_agreement_pct: number;
    mean_abs_prob_diff: number;
    max_abs_prob_diff: number;
    tflm_tensor_arena_status: string;
    float_test_metrics: Record<string, number>;
    int8_test_metrics: Record<string, number>;
  };
  noise_stress_test: Array<{
    noise_level: string;
    cloud_accuracy: number;
    cloud_f1: number;
    cloud_recall: number;
    edge_f1?: number;
    edge_recall?: number;
  }> | null;
  patent_status: string;
  patent_note: string;
  disclaimer: string;
}

export type PageId = "live" | "history" | "calibration" | "simulator" | "model";
