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
}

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
  chain: ChainBlock[];
  stages: StageResult[];
  warnings: string[];
  errors: string[];
}
