//! Pure-Rust offline PNG plot and crystal-structure renderer for `baandi mcp` visual results.
//!
//! Zero external crate dependencies and zero `unsafe` code: encodes valid RFC-compliant
//! 8-bit RGB PNG images (zlib stored-block DEFLATE + Adler-32 + IEEE CRC-32) so visual
//! diagnostics work identically in any offline environment and render directly inside
//! MCP-capable LLM windows via `ImageContent`.

use crate::monitor;

/// Policy change marker overlaid on an SCF convergence plot.
#[derive(Clone, Debug)]
pub struct PolicyMarker {
    pub map_index: usize,
    pub label: String,
}

/// High-symmetry label tick on a band-structure k-path.
#[derive(Clone, Debug)]
pub struct BandTick {
    pub distance: f64,
    pub label: String,
}

/// Summary row for a multi-job comparison chart.
#[derive(Clone, Debug)]
pub struct CompareEntry {
    pub label: String,
    pub status: String,
    pub energy_ha: Option<f64>,
    pub maps: usize,
}

/// Standard RFC 4648 base64 encoder (no line wraps).
pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Rgb(u8, u8, u8);

const BG: Rgb = Rgb(255, 255, 255);
const PANEL_BG: Rgb = Rgb(248, 250, 252);
const GRID: Rgb = Rgb(226, 232, 240);
const BORDER: Rgb = Rgb(148, 163, 184);
const INK: Rgb = Rgb(15, 23, 42);
const MUTED: Rgb = Rgb(71, 85, 105);
const BLUE: Rgb = Rgb(37, 99, 235);
const TEAL: Rgb = Rgb(13, 148, 136);
const RED: Rgb = Rgb(220, 38, 38);
const GREEN: Rgb = Rgb(22, 163, 74);
const ORANGE: Rgb = Rgb(234, 88, 12);
const PURPLE: Rgb = Rgb(124, 58, 237);
const AMBER: Rgb = Rgb(217, 119, 6);
const LIGHT_BLUE: Rgb = Rgb(191, 219, 254);

const SPECIES_PALETTE: &[Rgb] = &[
    BLUE,
    RED,
    TEAL,
    ORANGE,
    PURPLE,
    GREEN,
    AMBER,
    Rgb(100, 116, 139),
];

struct Canvas {
    w: usize,
    h: usize,
    pixels: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: Rgb) -> Self {
        let mut pixels = vec![0u8; w * h * 3];
        for px in pixels.as_chunks_mut::<3>().0 {
            px[0] = bg.0;
            px[1] = bg.1;
            px[2] = bg.2;
        }
        Self { w, h, pixels }
    }

    fn set(&mut self, x: i32, y: i32, c: Rgb) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.pixels[idx] = c.0;
        self.pixels[idx + 1] = c.1;
        self.pixels[idx + 2] = c.2;
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Rgb) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.w as i32);
        let y1 = (y + h).min(self.h as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.set(px, py, c);
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Rgb) {
        self.draw_line(x, y, x + w, y, c, 1);
        self.draw_line(x, y + h, x + w, y + h, c, 1);
        self.draw_line(x, y, x, y + h, c, 1);
        self.draw_line(x + w, y, x + w, y + h, c, 1);
    }

    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: Rgb, thickness: i32) {
        let mut x = x0;
        let mut y = y0;
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let r = (thickness - 1).max(0);
        loop {
            for oy in -r..=r {
                for ox in -r..=r {
                    self.set(x + ox, y + oy, c);
                }
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn draw_dashed_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: Rgb, dash: i32) {
        let dx = (x1 - x0) as f64;
        let dy = (y1 - y0) as f64;
        let len = dx.hypot(dy);
        if len < 1.0 {
            return;
        }
        let steps = len.ceil() as i32;
        for i in 0..=steps {
            if (i / dash.max(1)) % 2 == 0 {
                let t = i as f64 / steps as f64;
                let px = (x0 as f64 + dx * t).round() as i32;
                let py = (y0 as f64 + dy * t).round() as i32;
                self.set(px, py, c);
            }
        }
    }

    fn fill_circle(&mut self, cx: i32, cy: i32, r: i32, c: Rgb) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }

    fn stroke_circle(&mut self, cx: i32, cy: i32, r: i32, c: Rgb) {
        let inner = (r - 1).max(0) * (r - 1).max(0);
        let outer = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dy * dy;
                if d2 <= outer && d2 >= inner {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }

    fn draw_text(&mut self, x: i32, y: i32, text: &str, c: Rgb, scale: i32) {
        let mut cursor = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 == 1 {
                        self.fill_rect(
                            cursor + col * scale,
                            y + row as i32 * scale,
                            scale,
                            scale,
                            c,
                        );
                    }
                }
            }
            cursor += 6 * scale;
        }
    }

    fn encode_png(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() + 128);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

        // IHDR: width, height, bit_depth=8, color_type=2 (RGB), compression=0, filter=0, interlace=0
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(self.w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(self.h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        write_png_chunk(&mut out, b"IHDR", &ihdr);

        // Build filtered scanlines (filter type 0 = None per row).
        let row_bytes = self.w * 3;
        let mut raw = Vec::with_capacity(self.h * (row_bytes + 1));
        for row in 0..self.h {
            raw.push(0);
            let start = row * row_bytes;
            raw.extend_from_slice(&self.pixels[start..start + row_bytes]);
        }

        // Wrap raw data in zlib stored-block stream (RFC 1950 + RFC 1951).
        let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
        zlib.push(0x78);
        zlib.push(0x01);
        let mut offset = 0usize;
        while offset < raw.len() {
            let remaining = raw.len() - offset;
            let block_len = remaining.min(65535);
            let is_final = offset + block_len >= raw.len();
            zlib.push(if is_final { 0x01 } else { 0x00 });
            let len_u16 = block_len as u16;
            zlib.extend_from_slice(&len_u16.to_le_bytes());
            zlib.extend_from_slice(&(!len_u16).to_le_bytes());
            zlib.extend_from_slice(&raw[offset..offset + block_len]);
            offset += block_len;
        }
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        write_png_chunk(&mut out, b"IDAT", &zlib);
        write_png_chunk(&mut out, b"IEND", &[]);
        out
    }
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, chunk_type);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

/// Render SCF convergence (`log10(dr2_ry)` and `log10(|dE|)` vs map) as PNG bytes.
pub fn render_scf_convergence(
    title: &str,
    state: &monitor::State,
    markers: &[PolicyMarker],
) -> Vec<u8> {
    let (w, h) = (760, 420);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 16, &truncate(title, 58), INK, 2);

    let px = 78i32;
    let py = 54i32;
    let pw = 650i32;
    let ph = 290i32;
    c.fill_rect(px, py, pw, ph, PANEL_BG);

    let Some(cycle) = state.cycles.last() else {
        c.stroke_rect(px, py, pw, ph, BORDER);
        c.draw_text(
            px + 20,
            py + ph / 2 - 8,
            "No SCF maps recorded yet",
            MUTED,
            2,
        );
        return c.encode_png();
    };

    let mut dr2_pts: Vec<(usize, f64)> = Vec::new();
    let mut de_pts: Vec<(usize, f64)> = Vec::new();
    for (idx, m) in cycle.maps.iter().enumerate() {
        if m.dr2_ry.is_finite() && m.dr2_ry > 0.0 {
            dr2_pts.push((idx + 1, m.dr2_ry.log10()));
        }
        if let Some(de) = m.de_ha
            && de.is_finite()
            && de.abs() > 0.0
        {
            de_pts.push((idx + 1, de.abs().log10()));
        }
    }

    let thr_log = if cycle.threshold_ry.is_finite() && cycle.threshold_ry > 0.0 {
        Some(cycle.threshold_ry.log10())
    } else {
        None
    };

    let mut y_min = thr_log.unwrap_or(-10.0);
    let mut y_max = -1.0f64;
    for &(_, v) in dr2_pts.iter().chain(de_pts.iter()) {
        y_min = y_min.min(v);
        y_max = y_max.max(v);
    }
    y_min = (y_min - 0.8).floor();
    y_max = (y_max + 0.8).ceil().max(y_min + 2.0);
    let n_x = cycle.maps.len().max(2);

    let map_x = |i: usize| -> i32 {
        let t = (i.saturating_sub(1)) as f64 / (n_x - 1).max(1) as f64;
        px + 12 + (t * (pw - 24) as f64).round() as i32
    };
    let map_y = |v: f64| -> i32 {
        let t = ((v - y_min) / (y_max - y_min)).clamp(0.0, 1.0);
        py + ph - 10 - (t * (ph - 20) as f64).round() as i32
    };

    // Gridlines and Y labels
    let ticks = 5;
    for k in 0..=ticks {
        let val = y_min + (y_max - y_min) * (k as f64 / ticks as f64);
        let gy = map_y(val);
        c.draw_line(px, gy, px + pw, gy, GRID, 1);
        let lbl = format!("1e{val:>+.0}");
        c.draw_text(14, gy - 4, &lbl, MUTED, 1);
    }

    // X ticks
    let x_step = (n_x / 6).max(1);
    for i in (1..=n_x).step_by(x_step) {
        let gx = map_x(i);
        c.draw_line(gx, py, gx, py + ph, GRID, 1);
        c.draw_text(gx - 6, py + ph + 8, &i.to_string(), MUTED, 1);
    }

    // Threshold line
    if let Some(tl) = thr_log {
        let ty = map_y(tl);
        c.draw_dashed_line(px, ty, px + pw, ty, GREEN, 6);
        c.draw_text(px + pw - 90, ty - 11, "threshold", GREEN, 1);
    }

    // Policy markers
    for m in markers {
        if m.map_index >= 1 && m.map_index <= n_x {
            let mx = map_x(m.map_index);
            c.draw_dashed_line(mx, py, mx, py + ph, ORANGE, 4);
            c.draw_text(mx + 3, py + 6, &truncate(&m.label, 14), ORANGE, 1);
        }
    }

    // Plot series
    draw_series(&mut c, &dr2_pts, &map_x, &map_y, BLUE);
    draw_series(&mut c, &de_pts, &map_x, &map_y, TEAL);

    c.stroke_rect(px, py, pw, ph, BORDER);

    // Legend & summary footer
    c.draw_line(px, 372, px + 22, 372, BLUE, 2);
    c.draw_text(px + 28, 369, "log10(dr2 Ry)", INK, 1);
    c.draw_line(px + 130, 372, px + 152, 372, TEAL, 2);
    c.draw_text(px + 158, 369, "log10(|dE| Ha)", INK, 1);
    c.draw_line(px + 270, 372, px + 292, 372, GREEN, 2);
    c.draw_text(px + 298, 369, "threshold", INK, 1);
    if !markers.is_empty() {
        c.draw_line(px + 380, 372, px + 402, 372, ORANGE, 2);
        c.draw_text(px + 408, 369, "policy steer", INK, 1);
    }

    let last = cycle.maps.last();
    let footer = format!(
        "Cycle {} | Maps: {} | Last dr2: {} Ry | Last E: {} Ha | Elapsed: {:.1}s",
        cycle.index,
        cycle.maps.len(),
        last.map_or_else(|| "-".into(), |m| format!("{:.2e}", m.dr2_ry)),
        last.and_then(|m| m.energy_ha)
            .map_or_else(|| "-".into(), |e| format!("{e:.6}")),
        state.elapsed_s
    );
    c.draw_text(20, 394, &truncate(&footer, 118), MUTED, 1);
    c.encode_png()
}

/// Render ionic relaxation trajectory (Energy + log10 max force) as PNG bytes.
pub fn render_relax_trajectory(title: &str, state: &monitor::State) -> Vec<u8> {
    let (w, h) = (760, 480);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 14, &truncate(title, 58), INK, 2);

    let px = 86i32;
    let pw = 640i32;
    let p1y = 50i32;
    let p1h = 165i32;
    let p2y = 248i32;
    let p2h = 165i32;

    c.fill_rect(px, p1y, pw, p1h, PANEL_BG);
    c.fill_rect(px, p2y, pw, p2h, PANEL_BG);

    if state.steps.is_empty() {
        c.stroke_rect(px, p1y, pw, p1h, BORDER);
        c.stroke_rect(px, p2y, pw, p2h, BORDER);
        c.draw_text(
            px + 20,
            p1y + 74,
            "No relaxation steps recorded yet",
            MUTED,
            2,
        );
        return c.encode_png();
    }

    let n = state.steps.len().max(2);
    let map_x = |i: usize| -> i32 {
        let t = i.saturating_sub(1) as f64 / (n - 1).max(1) as f64;
        px + 12 + (t * (pw - 24) as f64).round() as i32
    };

    // Panel 1: Energy
    let e_pts: Vec<(usize, f64)> = state
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| (i + 1, s.energy_ha))
        .collect();
    let (mut e_min, mut e_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(_, e) in &e_pts {
        e_min = e_min.min(e);
        e_max = e_max.max(e);
    }
    let e_span = (e_max - e_min).max(1e-6);
    e_min -= 0.1 * e_span;
    e_max += 0.1 * e_span;
    let map_e = |v: f64| -> i32 {
        let t = ((v - e_min) / (e_max - e_min)).clamp(0.0, 1.0);
        p1y + p1h - 10 - (t * (p1h - 20) as f64).round() as i32
    };
    for k in 0..=4 {
        let v = e_min + (e_max - e_min) * (k as f64 / 4.0);
        let gy = map_e(v);
        c.draw_line(px, gy, px + pw, gy, GRID, 1);
        c.draw_text(8, gy - 4, &format!("{v:.4}"), MUTED, 1);
    }
    draw_series(&mut c, &e_pts, &map_x, &map_e, BLUE);
    c.stroke_rect(px, p1y, pw, p1h, BORDER);
    c.draw_text(px + 8, p1y + 6, "Total Energy (Ha)", BLUE, 1);

    // Panel 2: log10(max |F|)
    let f_pts: Vec<(usize, f64)> = state
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| s.max_force_ha_bohr.is_finite() && s.max_force_ha_bohr > 0.0)
        .map(|(i, s)| (i + 1, s.max_force_ha_bohr.log10()))
        .collect();
    let ftol = state
        .start
        .as_ref()
        .and_then(|s| s["system"]["relax"]["force_tol_ha_bohr"].as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(f64::log10);
    let mut f_min = ftol.unwrap_or(-5.0);
    let mut f_max = -1.0f64;
    for &(_, v) in &f_pts {
        f_min = f_min.min(v);
        f_max = f_max.max(v);
    }
    f_min = (f_min - 0.6).floor();
    f_max = (f_max + 0.6).ceil().max(f_min + 2.0);
    let map_f = |v: f64| -> i32 {
        let t = ((v - f_min) / (f_max - f_min)).clamp(0.0, 1.0);
        p2y + p2h - 10 - (t * (p2h - 20) as f64).round() as i32
    };
    for k in 0..=4 {
        let v = f_min + (f_max - f_min) * (k as f64 / 4.0);
        let gy = map_f(v);
        c.draw_line(px, gy, px + pw, gy, GRID, 1);
        c.draw_text(14, gy - 4, &format!("1e{v:>+.0}"), MUTED, 1);
    }
    if let Some(tl) = ftol {
        let ty = map_f(tl);
        c.draw_dashed_line(px, ty, px + pw, ty, GREEN, 6);
        c.draw_text(px + pw - 96, ty - 11, "force_tol", GREEN, 1);
    }
    draw_series(&mut c, &f_pts, &map_x, &map_f, RED);
    c.stroke_rect(px, p2y, pw, p2h, BORDER);
    c.draw_text(px + 8, p2y + 6, "log10(max |F| Ha/Bohr)", RED, 1);

    let last = state.steps.last().unwrap();
    let footer = format!(
        "Steps: {} | Last E: {:.6} Ha | Last max|F|: {:.3e} Ha/Bohr | Elapsed: {:.1}s",
        state.steps.len(),
        last.energy_ha,
        last.max_force_ha_bohr,
        state.elapsed_s
    );
    c.draw_text(20, 444, &truncate(&footer, 118), MUTED, 1);
    c.encode_png()
}

/// Render 3 orthogonal crystal structure projections (`X-Y`, `Y-Z`, `X-Z`) in Angstrom.
/// `lattice_bohr` columns are `[a, b, c]`; `atoms` are `(species, cartesian_bohr)`.
pub fn render_structure_preview(
    title: &str,
    lattice_bohr: [[f64; 3]; 3],
    atoms: &[(String, [f64; 3])],
) -> Vec<u8> {
    const BOHR_TO_ANG: f64 = 0.529_177_210_903;
    let (w, h) = (840, 380);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 14, &truncate(title, 62), INK, 2);

    let mut lat_ang = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            lat_ang[i][j] = lattice_bohr[i][j] * BOHR_TO_ANG;
        }
    }
    // Cell corners (8 vertices of parallelepiped): v = s0*a + s1*b + s2*c
    let a = [lat_ang[0][0], lat_ang[1][0], lat_ang[2][0]];
    let b = [lat_ang[0][1], lat_ang[1][1], lat_ang[2][1]];
    let cv = [lat_ang[0][2], lat_ang[1][2], lat_ang[2][2]];
    let mut corners = [[0.0f64; 3]; 8];
    for (idx, corner) in corners.iter_mut().enumerate() {
        let s0 = (idx & 1) as f64;
        let s1 = ((idx >> 1) & 1) as f64;
        let s2 = ((idx >> 2) & 1) as f64;
        for k in 0..3 {
            corner[k] = s0 * a[k] + s1 * b[k] + s2 * cv[k];
        }
    }
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (4, 5),
        (4, 6),
        (3, 7),
        (5, 7),
        (6, 7),
    ];

    let atoms_ang: Vec<(String, [f64; 3])> = atoms
        .iter()
        .map(|(sp, p)| {
            (
                sp.clone(),
                [p[0] * BOHR_TO_ANG, p[1] * BOHR_TO_ANG, p[2] * BOHR_TO_ANG],
            )
        })
        .collect();

    let mut species_list: Vec<String> = Vec::new();
    for (sp, _) in &atoms_ang {
        if !species_list.contains(sp) {
            species_list.push(sp.clone());
        }
    }

    let views: [(&str, usize, usize, i32); 3] = [
        ("X-Y (top)", 0, 1, 20),
        ("Y-Z (side)", 1, 2, 295),
        ("X-Z (front)", 0, 2, 570),
    ];
    let pw = 250i32;
    let ph = 240i32;
    let py = 54i32;

    for (label, ax, ay, px) in views {
        c.fill_rect(px, py, pw, ph, PANEL_BG);
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for pt in corners.iter().chain(atoms_ang.iter().map(|(_, p)| p)) {
            xmin = xmin.min(pt[ax]);
            xmax = xmax.max(pt[ax]);
            ymin = ymin.min(pt[ay]);
            ymax = ymax.max(pt[ay]);
        }
        let span = (xmax - xmin).max(ymax - ymin).max(1.0);
        let cx_mid = 0.5 * (xmin + xmax);
        let cy_mid = 0.5 * (ymin + ymax);
        let scale = (pw.min(ph) - 44) as f64 / span;
        let proj = |pt: &[f64; 3]| -> (i32, i32) {
            let sx = px + pw / 2 + ((pt[ax] - cx_mid) * scale).round() as i32;
            let sy = py + ph / 2 - ((pt[ay] - cy_mid) * scale).round() as i32;
            (sx, sy)
        };

        for (u, v) in EDGES {
            let (x0, y0) = proj(&corners[u]);
            let (x1, y1) = proj(&corners[v]);
            c.draw_line(x0, y0, x1, y1, BORDER, 1);
        }

        let radius = if atoms_ang.len() > 40 { 4 } else { 7 };
        for (sp, pt) in &atoms_ang {
            let color_idx = species_list.iter().position(|s| s == sp).unwrap_or(0);
            let col = SPECIES_PALETTE[color_idx % SPECIES_PALETTE.len()];
            let (sx, sy) = proj(pt);
            c.fill_circle(sx, sy, radius, col);
            c.stroke_circle(sx, sy, radius, INK);
        }
        c.stroke_rect(px, py, pw, ph, BORDER);
        c.draw_text(px + 8, py + 6, label, INK, 1);
    }

    // Species legend
    let mut lx = 20;
    for (idx, sp) in species_list.iter().enumerate() {
        let col = SPECIES_PALETTE[idx % SPECIES_PALETTE.len()];
        let count = atoms_ang.iter().filter(|(s, _)| s == sp).count();
        c.fill_circle(lx + 6, 316, 6, col);
        c.stroke_circle(lx + 6, 316, 6, INK);
        let txt = format!("{sp}({count})");
        c.draw_text(lx + 18, 312, &txt, INK, 1);
        lx += 24 + (txt.len() as i32) * 6;
    }

    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let footer = format!(
        "Atoms: {} | |a|={:.2} A, |b|={:.2} A, |c|={:.2} A",
        atoms_ang.len(),
        norm(a),
        norm(b),
        norm(cv)
    );
    c.draw_text(20, 344, &truncate(&footer, 130), MUTED, 1);
    c.encode_png()
}

/// Render a multi-job energy & status comparison bar chart.
pub fn render_job_comparison(title: &str, entries: &[CompareEntry]) -> Vec<u8> {
    let rows = entries.len().max(1);
    let w = 760usize;
    let h = (110 + rows * 44).clamp(220, 720);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 16, &truncate(title, 58), INK, 2);

    let min_e = entries
        .iter()
        .filter_map(|e| e.energy_ha)
        .fold(f64::INFINITY, f64::min);
    let max_de_ev = entries
        .iter()
        .filter_map(|e| e.energy_ha.map(|v| (v - min_e) * 27.211_386_245_988))
        .fold(0.0f64, f64::max)
        .max(1e-6);

    let bar_x = 240i32;
    let bar_max_w = 340i32;

    for (idx, e) in entries.iter().enumerate() {
        let y = 62 + idx as i32 * 44;
        c.fill_rect(20, y - 4, w as i32 - 40, 34, PANEL_BG);
        c.stroke_rect(20, y - 4, w as i32 - 40, 34, GRID);
        c.draw_text(28, y + 6, &truncate(&e.label, 30), INK, 1);

        let bar_col = match e.status.as_str() {
            "completed" => GREEN,
            "running" => BLUE,
            "queued" => AMBER,
            "cancelled" | "blocked" => MUTED,
            _ => RED,
        };
        if let Some(en) = e.energy_ha {
            let de_ev = (en - min_e) * 27.211_386_245_988;
            let bw = ((de_ev / max_de_ev) * bar_max_w as f64).round() as i32;
            c.fill_rect(bar_x, y + 4, bw.max(6), 16, bar_col);
            let txt = format!("+{de_ev:.4} eV ({} maps)", e.maps);
            c.draw_text(bar_x + bar_max_w + 12, y + 6, &truncate(&txt, 26), INK, 1);
        } else {
            c.draw_text(
                bar_x,
                y + 6,
                &format!("{} ({} maps)", e.status, e.maps),
                bar_col,
                1,
            );
        }
    }

    if min_e.is_finite() {
        c.draw_text(
            20,
            h as i32 - 24,
            &format!("Reference minimum energy: {min_e:.8} Ha (bars show dE in eV)"),
            MUTED,
            1,
        );
    }
    c.encode_png()
}

/// Render a DOS curve (energy in eV vs states/eV) with optional Fermi level line.
pub fn render_dos_plot(
    title: &str,
    energies_ev: &[f64],
    dos_vals: &[f64],
    fermi_ev: Option<f64>,
) -> Vec<u8> {
    let (w, h) = (760, 380);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 14, &truncate(title, 58), INK, 2);

    let px = 72i32;
    let py = 52i32;
    let pw = 656i32;
    let ph = 266i32;
    c.fill_rect(px, py, pw, ph, PANEL_BG);

    if energies_ev.len() < 2 || energies_ev.len() != dos_vals.len() {
        c.stroke_rect(px, py, pw, ph, BORDER);
        c.draw_text(px + 20, py + 120, "No DOS data available", MUTED, 2);
        return c.encode_png();
    }

    let emin = energies_ev.iter().copied().fold(f64::INFINITY, f64::min);
    let emax = energies_ev
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(emin + 1e-3);
    let dmax = dos_vals.iter().copied().fold(0.0f64, f64::max).max(1e-6) * 1.1;

    let map_x = |e: f64| -> i32 {
        let t = ((e - emin) / (emax - emin)).clamp(0.0, 1.0);
        px + 8 + (t * (pw - 16) as f64).round() as i32
    };
    let map_y = |d: f64| -> i32 {
        let t = (d / dmax).clamp(0.0, 1.0);
        py + ph - 8 - (t * (ph - 16) as f64).round() as i32
    };

    for k in 0..=4 {
        let v = dmax * k as f64 / 4.0;
        let gy = map_y(v);
        c.draw_line(px, gy, px + pw, gy, GRID, 1);
        c.draw_text(14, gy - 4, &format!("{v:.2}"), MUTED, 1);
    }

    let base_y = map_y(0.0);
    for i in 0..energies_ev.len() {
        let x = map_x(energies_ev[i]);
        let y = map_y(dos_vals[i]);
        c.draw_line(x, base_y, x, y, LIGHT_BLUE, 1);
    }
    for i in 1..energies_ev.len() {
        c.draw_line(
            map_x(energies_ev[i - 1]),
            map_y(dos_vals[i - 1]),
            map_x(energies_ev[i]),
            map_y(dos_vals[i]),
            BLUE,
            1,
        );
    }
    if let Some(ef) = fermi_ev
        && ef >= emin
        && ef <= emax
    {
        let fx = map_x(ef);
        c.draw_dashed_line(fx, py, fx, py + ph, RED, 5);
        c.draw_text(fx + 4, py + 8, "E_F", RED, 1);
    }
    c.stroke_rect(px, py, pw, ph, BORDER);
    c.draw_text(
        20,
        344,
        &format!("Energy range: [{emin:.2}, {emax:.2}] eV | Max DOS: {dmax:.2}"),
        MUTED,
        1,
    );
    c.encode_png()
}

/// Render a band-structure diagram from `bands.csv` (`distances` in 1/Bohr, `bands[band_idx][k_idx]` in eV relative to VBM).
pub fn render_bands_plot(
    title: &str,
    distances: &[f64],
    bands: &[Vec<f64>],
    ticks: &[BandTick],
    breaks: &[usize],
    gap_ev: Option<f64>,
) -> Vec<u8> {
    let (w, h) = (760, 440);
    let mut c = Canvas::new(w, h, BG);
    c.draw_text(20, 14, &truncate(title, 58), INK, 2);

    let px = 72i32;
    let py = 52i32;
    let pw = 656i32;
    let ph = 310i32;
    c.fill_rect(px, py, pw, ph, PANEL_BG);

    if distances.len() < 2 || bands.is_empty() {
        c.stroke_rect(px, py, pw, ph, BORDER);
        c.draw_text(px + 20, py + 140, "No band data available", MUTED, 2);
        return c.encode_png();
    }

    let dmin = distances.first().copied().unwrap_or(0.0);
    let dmax = distances.last().copied().unwrap_or(1.0).max(dmin + 1e-6);
    let mut emin = f64::INFINITY;
    let mut emax = f64::NEG_INFINITY;
    for b in bands {
        for &e in b {
            if e.is_finite() {
                emin = emin.min(e);
                emax = emax.max(e);
            }
        }
    }
    if !emin.is_finite() || !emax.is_finite() {
        emin = -5.0;
        emax = 5.0;
    }
    let span = (emax - emin).max(1.0);
    emin = (emin - 0.08 * span).floor();
    emax = (emax + 0.08 * span).ceil();

    let map_x = |d: f64| -> i32 {
        let t = ((d - dmin) / (dmax - dmin)).clamp(0.0, 1.0);
        px + 8 + (t * (pw - 16) as f64).round() as i32
    };
    let map_y = |e: f64| -> i32 {
        let t = ((e - emin) / (emax - emin)).clamp(0.0, 1.0);
        py + ph - 8 - (t * (ph - 16) as f64).round() as i32
    };

    // Horizontal Y gridlines
    for k in 0..=5 {
        let v = emin + (emax - emin) * (k as f64 / 5.0);
        let gy = map_y(v);
        c.draw_line(px, gy, px + pw, gy, GRID, 1);
        c.draw_text(10, gy - 4, &format!("{v:>+.1}"), MUTED, 1);
    }

    // Reference VBM / Fermi zero line
    if emin <= 0.0 && emax >= 0.0 {
        let zy = map_y(0.0);
        c.draw_dashed_line(px, zy, px + pw, zy, RED, 5);
        c.draw_text(px + pw - 56, zy - 10, "VBM 0 eV", RED, 1);
    }

    // High-symmetry vertical lines and labels
    for tick in ticks {
        let tx = map_x(tick.distance);
        c.draw_dashed_line(tx, py, tx, py + ph, BORDER, 4);
        c.draw_text(tx - 6, py + ph + 10, &truncate(&tick.label, 8), INK, 1);
    }

    // Band curves (skip across path breaks)
    for b in bands {
        for i in 1..distances.len().min(b.len()) {
            if breaks.contains(&i) {
                continue;
            }
            let (e0, e1) = (b[i - 1], b[i]);
            if e0.is_finite() && e1.is_finite() {
                c.draw_line(
                    map_x(distances[i - 1]),
                    map_y(e0),
                    map_x(distances[i]),
                    map_y(e1),
                    BLUE,
                    1,
                );
            }
        }
    }

    c.stroke_rect(px, py, pw, ph, BORDER);
    let footer = format!(
        "Bands: {} | k-points: {} | Energy ref: VBM (0 eV) | Gap: {}",
        bands.len(),
        distances.len(),
        gap_ev.map_or_else(|| "-".into(), |g| format!("{g:.4} eV"))
    );
    c.draw_text(20, 404, &truncate(&footer, 118), MUTED, 1);
    c.encode_png()
}

/// Write a self-contained offline HTML report (zero external CDN or third-party scripts).
pub fn write_offline_html_report(
    out_path: &std::path::Path,
    title: &str,
    summary_rows: &[(&str, String)],
    figures: &[(&str, &[u8])],
    audit_json: &[serde_json::Value],
) -> Result<(), String> {
    let mut html = String::with_capacity(8192);
    html.push_str(
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\
         <title>",
    );
    html.push_str(&escape_html(title));
    html.push_str(
        "</title><style>\
         body{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;max-width:960px;margin:28px auto;padding:0 18px;color:#0f172a;background:#f8fafc;}\
         h1{font-size:1.5rem;margin-bottom:4px;} h2{font-size:1.1rem;margin-top:24px;border-bottom:1px solid #cbd5e1;padding-bottom:4px;}\
         table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #cbd5e1;margin:12px 0;}\
         th,td{text-align:left;padding:8px 12px;border-bottom:1px solid #e2e8f0;font-size:0.9rem;}\
         th{background:#f1f5f9;width:30%;color:#334155;}\
         .fig{background:#fff;border:1px solid #cbd5e1;padding:12px;margin:14px 0;border-radius:6px;}\
         .fig img{max-width:100%;height:auto;display:block;}\
         .cap{font-size:0.85rem;color:#475569;margin-top:6px;}\
         pre{background:#0f172a;color:#e2e8f0;padding:12px;border-radius:6px;overflow-x:auto;font-size:0.8rem;}\
         </style></head><body><h1>",
    );
    html.push_str(&escape_html(title));
    html.push_str("</h1><p style=\"color:#475569;font-size:0.85rem;\">Offline self-contained BAANDI report (no external scripts or network assets).</p>");
    html.push_str("<h2>Summary</h2><table>");
    for (k, v) in summary_rows {
        html.push_str("<tr><th>");
        html.push_str(&escape_html(k));
        html.push_str("</th><td>");
        html.push_str(&escape_html(v));
        html.push_str("</td></tr>");
    }
    html.push_str("</table>");
    if !figures.is_empty() {
        html.push_str("<h2>Visualizations</h2>");
        for (caption, png) in figures {
            html.push_str("<div class=\"fig\"><img src=\"data:image/png;base64,");
            html.push_str(&base64_encode(png));
            html.push_str("\" alt=\"");
            html.push_str(&escape_html(caption));
            html.push_str("\"><div class=\"cap\">");
            html.push_str(&escape_html(caption));
            html.push_str("</div></div>");
        }
    }
    if !audit_json.is_empty() {
        html.push_str("<h2>Mid-Flight Control Audit</h2><pre>");
        let pretty = serde_json::to_string_pretty(audit_json).unwrap_or_default();
        html.push_str(&escape_html(&pretty));
        html.push_str("</pre>");
    }
    html.push_str("</body></html>");
    std::fs::write(out_path, html).map_err(|e| format!("write {}: {e}", out_path.display()))
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn draw_series(
    c: &mut Canvas,
    pts: &[(usize, f64)],
    map_x: &impl Fn(usize) -> i32,
    map_y: &impl Fn(f64) -> i32,
    color: Rgb,
) {
    for win in pts.windows(2) {
        let (x0, y0) = (map_x(win[0].0), map_y(win[0].1));
        let (x1, y1) = (map_x(win[1].0), map_y(win[1].1));
        c.draw_line(x0, y0, x1, y1, color, 1);
    }
    for &(i, v) in pts {
        c.fill_circle(map_x(i), map_y(v), 3, color);
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Minimal 5x7 ASCII bitmap font (uppercase/lowercase/digits/punctuation).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_output_has_valid_signature_and_chunks() {
        let state = monitor::State::parse(
            "{\"v\":1,\"seq\":1,\"t\":1.0,\"elapsed_s\":0.1,\"event\":\"scf_start\",\"cycle\":1,\"threshold_ry\":1e-6}\n\
             {\"v\":1,\"seq\":2,\"t\":2.0,\"elapsed_s\":1.0,\"event\":\"scf_map\",\"cycle\":1,\"iteration\":1,\"kind\":\"ordinary\",\"dr2_ry\":1e-1,\"energy_ha\":-7.8,\"de_ha\":-0.1,\"seconds\":0.9}\n\
             {\"v\":1,\"seq\":3,\"t\":3.0,\"elapsed_s\":2.0,\"event\":\"scf_map\",\"cycle\":1,\"iteration\":2,\"kind\":\"ordinary\",\"dr2_ry\":1e-4,\"energy_ha\":-7.9,\"de_ha\":-0.01,\"seconds\":1.0}\n",
        );
        let bytes = render_scf_convergence(
            "Si SCF",
            &state,
            &[PolicyMarker {
                map_index: 2,
                label: "beta=0.15".into(),
            }],
        );
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(bytes.windows(4).any(|w| w == b"IHDR"));
        assert!(bytes.windows(4).any(|w| w == b"IDAT"));
        assert!(bytes.windows(4).any(|w| w == b"IEND"));
        let b64 = base64_encode(&bytes);
        assert!(b64.starts_with("iVBORw0KGgo"));
    }

    #[test]
    fn structure_and_comparison_render_valid_pngs() {
        let png = render_structure_preview(
            "Si2",
            [[10.2, 0.0, 0.0], [0.0, 10.2, 0.0], [0.0, 0.0, 10.2]],
            &[
                ("Si".into(), [0.0, 0.0, 0.0]),
                ("Si".into(), [2.55, 2.55, 2.55]),
            ],
        );
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let cmp = render_job_comparison(
            "Vacuum vs Water",
            &[
                CompareEntry {
                    label: "j001-vacuum".into(),
                    status: "completed".into(),
                    energy_ha: Some(-10.500),
                    maps: 12,
                },
                CompareEntry {
                    label: "j002-water".into(),
                    status: "completed".into(),
                    energy_ha: Some(-10.515),
                    maps: 15,
                },
            ],
        );
        assert!(cmp.starts_with(b"\x89PNG\r\n\x1a\n"));

        let bands_png = render_bands_plot(
            "Si Bands",
            &[0.0, 0.5, 1.0],
            &[vec![-2.0, -1.0, 0.0], vec![1.2, 1.5, 2.0]],
            &[
                BandTick {
                    distance: 0.0,
                    label: "G".into(),
                },
                BandTick {
                    distance: 1.0,
                    label: "X".into(),
                },
            ],
            &[],
            Some(1.2),
        );
        assert!(bands_png.starts_with(b"\x89PNG\r\n\x1a\n"));

        let report_path =
            std::env::temp_dir().join(format!("baandi-report-unit-{}.html", std::process::id()));
        write_offline_html_report(
            &report_path,
            "Si Report",
            &[("Energy", "-7.9 Ha".into())],
            &[("Bands", &bands_png)],
            &[],
        )
        .unwrap();
        let html = std::fs::read_to_string(&report_path).unwrap();
        assert!(html.contains("data:image/png;base64,iVBORw0KGgo"));
        assert!(!html.contains("http://") && !html.contains("https://"));
        let _ = std::fs::remove_file(&report_path);
    }
}
