export type ControlType = 'slider' | 'select' | 'number' | 'text';

export interface ControlSchema {
  name: string;
  label: string;
  type: ControlType;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  default: string | number;
  unit?: string;
  visible_when?: Record<string, string[]>;
}

export type BlockPreview =
  | {
      kind: 'ssb_profile';
      decades: { key: string; label: string; freq_hz: number; db: number }[];
    }
  | {
      kind: 'am_am';
      pin_db: number[];
      pout_db: number[];
      linear_db: number[];
    }
  | {
      kind: 'impulse';
      t_sym: number[];
      taps: number[];
    };

export interface RegistryBlock {
  block_type: string;
  display_name: string;
  bank_category: string;
  is_fixed: boolean;
  controls: ControlSchema[];
}

export interface VizFlags {
  spectrum: boolean;
  constellation: boolean;
  metrics: boolean;
}

export interface ChainBlock {
  instance_id: string;
  block_type: string;
  display_name: string;
  bank_category: string;
  is_fixed: boolean;
  params: Record<string, string | number>;
  viz: VizFlags;
}

export interface StageMetrics {
  evm_percent: number;
  evm_db: number;
  ber: number;
  mer_db: number | null;
  mer_is_inf: boolean;
}

export interface StageResult {
  instance_id: string;
  name: string;
  viz: VizFlags;
  acpr_db: number;
  obw_hz: number;
  obw_bounds_hz: [number, number];
  metrics: StageMetrics;
  freqs?: number[];
  psd_db?: number[];
  sym_i?: number[];
  sym_q?: number[];
  ideal_i?: number[];
  ideal_q?: number[];
}

export interface PipelineState {
  compute_ms: number;
  selected_block_id: string | null;
  selected_preview?: BlockPreview | null;
  chain: ChainBlock[];
  stages: StageResult[];
  warnings: string[];
  errors: string[];
}
