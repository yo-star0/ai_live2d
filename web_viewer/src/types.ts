/**
 * types.ts
 * Shared type definitions for the Live2D-lite web viewer.
 */

export interface BBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Centroid {
  x: number;
  y: number;
}

export interface CanvasSize {
  w: number;
  h: number;
}

export interface PartMeta {
  label: string;
  file: string;
  bbox: BBox;
  centroid: Centroid;
  canvas: CanvasSize;
  order: number;
}

export interface PartsJson {
  parts: PartMeta[];
}

/**
 * Per-layer parallax configuration.
 * depth=0 → no movement, depth=1 → full mouse offset
 */
export interface LayerConfig {
  labelPattern: RegExp;
  depth: number;       // 0.0 – 1.0
  maxOffset: number;   // maximum pixel displacement
}
