/**
 * PartsViewer.ts
 * PixiJS-based viewer that:
 *  - Loads transparent PNGs described in parts.json
 *  - Places each part at its correct canvas position
 *  - Applies per-layer parallax movement on mouse/pointer move
 *  - Attaches a SimpleMesh to each sprite so vertices can be manipulated later
 */

import * as PIXI from "pixi.js";
import { PartMeta, LayerConfig } from "./types";

// ── Parallax depth table ─────────────────────────────────────────────────────
// Adjust `depth` (0=static, 1=full mouse range) per label pattern.
const LAYER_CONFIGS: LayerConfig[] = [
  { labelPattern: /^background/, depth: 0.0,  maxOffset: 0   },
  { labelPattern: /^hair_back/,  depth: 0.05, maxOffset: 8   },
  { labelPattern: /^body/,       depth: 0.08, maxOffset: 10  },
  { labelPattern: /^neck/,       depth: 0.10, maxOffset: 12  },
  { labelPattern: /^face/,       depth: 0.12, maxOffset: 14  },
  { labelPattern: /^ear/,        depth: 0.13, maxOffset: 14  },
  { labelPattern: /^hair_front/, depth: 0.15, maxOffset: 18  },
  { labelPattern: /^eyebrow/,    depth: 0.17, maxOffset: 20  },
  { labelPattern: /^eye/,        depth: 0.18, maxOffset: 22  },
  { labelPattern: /^nose/,       depth: 0.16, maxOffset: 19  },
  { labelPattern: /^mouth/,      depth: 0.15, maxOffset: 18  },
  { labelPattern: /^accessory/,  depth: 0.20, maxOffset: 24  },
  { labelPattern: /.*/,          depth: 0.10, maxOffset: 12  }, // fallback
];

function getLayerConfig(label: string): LayerConfig {
  return (
    LAYER_CONFIGS.find((cfg) => cfg.labelPattern.test(label)) ??
    LAYER_CONFIGS[LAYER_CONFIGS.length - 1]
  );
}

// ── MeshSprite helper ────────────────────────────────────────────────────────
// Wraps a PixiJS SimpleMesh over the part texture so vertices can be
// deformed in future steps (e.g. for mouth open/close, eye blink).

interface MeshLayer {
  label: string;
  mesh: PIXI.SimpleMesh;
  baseX: number;   // rest position in canvas coords
  baseY: number;
  depth: number;
  maxOffset: number;
}

function buildQuadMesh(
  texture: PIXI.Texture,
  x: number,
  y: number,
  w: number,
  h: number,
  gridCols = 4,
  gridRows = 4,
): PIXI.SimpleMesh {
  // Build a subdivided quad so individual vertices can be moved.
  const cols = gridCols + 1;
  const rows = gridRows + 1;

  const vertices = new Float32Array(cols * rows * 2);
  const uvs      = new Float32Array(cols * rows * 2);
  const indices  = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = (r * cols + c) * 2;
      const tx = c / gridCols;
      const ty = r / gridRows;
      vertices[i]     = x + tx * w;
      vertices[i + 1] = y + ty * h;
      uvs[i]     = tx;
      uvs[i + 1] = ty;
    }
  }

  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const tl = r * cols + c;
      const tr = tl + 1;
      const bl = tl + cols;
      const br = bl + 1;
      indices.push(tl, tr, bl, tr, br, bl);
    }
  }

  const mesh = new PIXI.SimpleMesh(
    texture,
    vertices,
    uvs,
    new Uint16Array(indices),
    PIXI.DRAW_MODES.TRIANGLES,
  );
  return mesh;
}

// ── PartsViewer class ────────────────────────────────────────────────────────

export class PartsViewer {
  private app: PIXI.Application;
  private layers: MeshLayer[] = [];
  /** Current normalised mouse position (-1 to 1, centre = 0) */
  private mouseNX = 0;
  private mouseNY = 0;
  /** Smoothed position for lerp */
  private smoothNX = 0;
  private smoothNY = 0;

  constructor(containerId: string) {
    this.app = new PIXI.Application({
      backgroundColor: 0x1a1a2e,
      resizeTo: document.getElementById(containerId) ?? window,
      antialias: true,
    });

    const container = document.getElementById(containerId);
    if (!container) throw new Error(`Container #${containerId} not found`);
    container.appendChild(this.app.view as HTMLCanvasElement);

    this._bindMouseEvents(container);
    this.app.ticker.add(this._onTick.bind(this));
  }

  // ── Public API ─────────────────────────────────────────────────────────────

  async loadParts(jsonUrl: string, baseUrl: string): Promise<void> {
    const res  = await fetch(jsonUrl);
    const data = await res.json();
    const parts: PartMeta[] = data.parts;

    if (parts.length === 0) {
      console.warn("[PartsViewer] No parts found in JSON.");
      return;
    }

    // Use canvas size from first part to know the original image dimensions
    const canvasW = parts[0].canvas.w;
    const canvasH = parts[0].canvas.h;

    // Scale factor: fit the character inside the PixiJS renderer
    const scaleX = this.app.renderer.width  / canvasW;
    const scaleY = this.app.renderer.height / canvasH;
    const scale  = Math.min(scaleX, scaleY) * 0.9;

    const offsetX = (this.app.renderer.width  - canvasW * scale) / 2;
    const offsetY = (this.app.renderer.height - canvasH * scale) / 2;

    // Load all textures in parallel
    const textureMap = new Map<string, PIXI.Texture>();
    await Promise.all(
      parts.map(async (p) => {
        const url = `${baseUrl}/${p.file}`;
        const tex = await PIXI.Assets.load(url);
        textureMap.set(p.file, tex);
      }),
    );

    // Build mesh layers sorted by order (back → front)
    const sorted = [...parts].sort((a, b) => a.order - b.order);

    for (const part of sorted) {
      const texture = textureMap.get(part.file);
      if (!texture) continue;

      const cfg = getLayerConfig(part.label);

      // Position in scaled canvas coords
      const bx = part.bbox.x * scale + offsetX;
      const by = part.bbox.y * scale + offsetY;
      const bw = part.bbox.w * scale;
      const bh = part.bbox.h * scale;

      const mesh = buildQuadMesh(texture, bx, by, bw, bh);
      this.app.stage.addChild(mesh);

      this.layers.push({
        label:     part.label,
        mesh,
        baseX:     bx,
        baseY:     by,
        depth:     cfg.depth,
        maxOffset: cfg.maxOffset,
      });
    }

    console.log(`[PartsViewer] Loaded ${this.layers.length} parts.`);
  }

  // ── Tick (animation loop) ─────────────────────────────────────────────────

  private _onTick(): void {
    // Lerp smoothed mouse towards raw mouse (ease factor ≈ 0.1)
    const ease = 0.08;
    this.smoothNX += (this.mouseNX - this.smoothNX) * ease;
    this.smoothNY += (this.mouseNY - this.smoothNY) * ease;

    for (const layer of this.layers) {
      const dx = this.smoothNX * layer.depth * layer.maxOffset;
      const dy = this.smoothNY * layer.depth * layer.maxOffset;

      // Shift all vertices by (dx, dy) relative to their base position.
      // We do this by setting mesh.x/y (container offset) for simplicity.
      layer.mesh.x = dx;
      layer.mesh.y = dy;
    }
  }

  // ── Mouse / Pointer events ────────────────────────────────────────────────

  private _bindMouseEvents(el: HTMLElement): void {
    const update = (clientX: number, clientY: number) => {
      const rect = el.getBoundingClientRect();
      // Normalise to [-1, 1], centre = 0
      this.mouseNX = ((clientX - rect.left) / rect.width  - 0.5) * 2;
      this.mouseNY = ((clientY - rect.top)  / rect.height - 0.5) * 2;
    };

    el.addEventListener("mousemove", (e) => update(e.clientX, e.clientY));
    el.addEventListener("touchmove", (e) => {
      e.preventDefault();
      update(e.touches[0].clientX, e.touches[0].clientY);
    }, { passive: false });

    // Reset on leave
    el.addEventListener("mouseleave", () => {
      this.mouseNX = 0;
      this.mouseNY = 0;
    });
  }

  // ── Mesh vertex manipulation API (for future deformation) ─────────────────

  /**
   * Move a single vertex of a named part's mesh.
   * Useful for driving mouth / eye deformation from audio/face tracking.
   *
   * @param label      Part label (e.g. "mouth")
   * @param vertexIndex Index into the vertex buffer (0-based)
   * @param dx         X offset in pixels
   * @param dy         Y offset in pixels
   */
  deformVertex(label: string, vertexIndex: number, dx: number, dy: number): void {
    const layer = this.layers.find((l) => l.label === label);
    if (!layer) return;

    const verts = layer.mesh.geometry.getBuffer("aVertexPosition").data as Float32Array;
    const i = vertexIndex * 2;
    verts[i]     = layer.baseX + dx;
    verts[i + 1] = layer.baseY + dy;
    layer.mesh.geometry.getBuffer("aVertexPosition").update();
  }
}
