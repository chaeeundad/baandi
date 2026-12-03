//! Unified BAANDI MCP server (protocol 2025-06-18) supporting both `stdio` and
//! token-authenticated localhost `Streamable HTTP` (`127.0.0.1`) transports.
//!
//! Exposes 18 composable tools across 5 groups:
//! 1. Workspace & multi-job discovery / comparison (`inspect_workspace`, `list_jobs`, `compare_jobs`)
//! 2. Zero-tag input authoring & preflight (`get_schema`, `list_recipes`, `get_recipe`,
//!    `validate_input`, `explain_input`, `preview_structure`)
//! 3. Two-phase planning, non-blocking execution & forking (`plan_job`, `start_job`, `fork_job`)
//! 4. Live visual monitoring, diagnostics & verified results (`get_job_status`, `diagnose_job`,
//!    `get_job_results`)
//! 5. Safe-point mid-flight steering (`plan_policy_change`, `apply_policy_change`, `control_job`)

use crate::{
    config::Config,
    hi::{plot, recipes, session, steer, workspace::Workspace},
    monitor, progress,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
};

pub const PROTOCOL_VERSION: &str = "2025-06-18";
const MAX_FRAME_BYTES: usize = 2 * 1024 * 1024;

pub const SERVER_INSTRUCTIONS: &str = "\
BAANDI conversational DFT workbench (baandi hi / baandi mcp — experimental labs feature; tool schemas and workflows may evolve).
Workflow rules:
1. Call inspect_workspace (or check_host_health) first to see host readiness (RAM, load average, disk), existing structures, UPFs, running/completed/legacy jobs, active session info, and CPU budget. If host_health.status is 'overloaded', warn the user and do not bypass without explicit confirmation.
2. Multiple sessions may run on the same server under the current OS user. Use list_sessions and select_session to view or switch sessions. When the user types `/rename <new-name>` (or asks to rename the session), immediately call rename_session(name=...).
3. Never invent TOML keys or physical assumptions: consult get_schema and list_recipes/get_recipe, and ask the user for physically consequential choices (spin state, smearing, solvation, pseudopotentials).
4. Always use 2-phase confirmation: call plan_job (or fork_job) first, show the Plan Card + host health + structure preview + preflight status to the user, and call start_job(plan_id) only after user confirmation.
5. Calculations run in detached background workers. Use get_job_status(include_plot=true) and diagnose_job to inspect live progress and render SCF/relaxation plots directly in chat.
6. For mid-flight strategy adjustments on running jobs, call plan_policy_change first, confirm with the user, then call apply_policy_change(plan_id). For model/structure changes, use fork_job.
7. Structure visualization (VMD/VESTA-grade): When the user asks to inspect or visualize a structure, relaxation trajectory, forces, or volumetric field (charge/spin density, ELF, potential), prefer rendering a self-contained interactive 3D WebGL viewer in your client (Artifact/Canvas or standalone local HTML) using 3Dmol.js or Three.js (single-file WebGL works reliably in Artifacts/Canvas and local file:// without multi-chunk CORS failures). Include VESTA/VMD essentials: CPK/Jmol element colors and covalent radii with shaded 3D spheres and bonds, color-coded a/b/c unit-cell box, 1x1x1-3x3x3 supercell toggle, translucent coordination polyhedra toggle, a/b/c/isometric view snap buttons, click-to-measure bond distances/angles, force arrows and trajectory playback slider when present, dual-sign 3D isosurfaces with an isovalue slider for .cube/.xsf data, and PNG export. Use JSmol only as an optional alternative when serving over local HTTP and Jmol scripting is specifically requested; fall back to BAANDI's offline preview_structure PNG in terminal-only/offline sessions, and surface standard file paths (POSCAR, CIF, XSF/AXSF, .cube) for native desktop VESTA/VMD.";

pub struct McpServer {
    pinned_workspace: Option<PathBuf>,
    follow_active: bool,
    initialized: bool,
}

struct ToolOutput {
    json: Value,
    images: Vec<Vec<u8>>,
}

impl ToolOutput {
    fn text(json: Value) -> Self {
        Self {
            json,
            images: Vec::new(),
        }
    }

    fn with_image(mut self, png: Option<Vec<u8>>) -> Self {
        if let Some(bytes) = png {
            self.images.push(bytes);
        }
        self
    }

    fn into_mcp_result(self) -> Value {
        let mut content = vec![json!({
            "type": "text",
            "text": serde_json::to_string_pretty(&self.json).unwrap_or_else(|_| self.json.to_string()),
        })];
        for png in self.images {
            content.push(json!({
                "type": "image",
                "data": plot::base64_encode(&png),
                "mimeType": "image/png",
            }));
        }
        json!({
            "content": content,
            "isError": false,
        })
    }
}

impl McpServer {
    pub fn new(workspace: Option<PathBuf>, follow_active: bool) -> Self {
        Self {
            pinned_workspace: workspace,
            follow_active,
            initialized: false,
        }
    }

    fn resolve_workspace(&self, args: &Value) -> Result<Workspace, String> {
        if let Some(sel) = args.get("session").and_then(Value::as_str)
            && !sel.trim().is_empty()
        {
            let rec = session::find_session(sel)
                .ok_or_else(|| format!("session {sel:?} not found for current OS user"))?;
            return Ok(Workspace::open(rec.workspace));
        }
        if let Some(ws) = args.get("workspace").and_then(Value::as_str)
            && !ws.trim().is_empty()
        {
            return Ok(Workspace::open(ws));
        }
        if self.follow_active {
            if let Some(rec) = session::active_session() {
                return Ok(Workspace::open(rec.workspace));
            }
            if let Some(active) = crate::hi::workspace::get_active_workspace() {
                return Ok(Workspace::open(active));
            }
        }
        if let Some(pinned) = &self.pinned_workspace {
            return Ok(Workspace::open(pinned));
        }
        Ok(Workspace::open(
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        ))
    }

    /// Handle one JSON-RPC 2.0 frame. Returns `None` for notifications.
    pub fn handle_frame(&mut self, frame: &str) -> Option<Value> {
        let req: Value = match serde_json::from_str(frame) {
            Ok(v) => v,
            Err(_) => return Some(rpc_error(Value::Null, -32700, "parse error")),
        };
        if !req.is_object() || req["jsonrpc"] != "2.0" || !req["method"].is_string() {
            return Some(rpc_error(Value::Null, -32600, "invalid JSON-RPC request"));
        }
        let method = req["method"].as_str().unwrap_or("");
        // Notifications (no id) return None.
        let id = req.get("id").cloned()?;
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let result = match method {
            "initialize" => {
                self.initialized = true;
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "baandi",
                        "title": "BAANDI MCP (Experimental)",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": SERVER_INSTRUCTIONS
                })
            }
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tool_definitions() }),
            "prompts/list" => json!({ "prompts": prompt_definitions() }),
            "prompts/get" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(rpc_error(id, -32602, "missing prompt name"));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match get_prompt(name, &args) {
                    Ok(v) => v,
                    Err(msg) => return Some(rpc_error(id, -32602, &msg)),
                }
            }
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(rpc_error(id, -32602, "missing tool name"));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match self.dispatch_tool(name, &args) {
                    Ok(out) => out.into_mcp_result(),
                    Err(msg) => json!({
                        "content": [{ "type": "text", "text": msg }],
                        "isError": true
                    }),
                }
            }
            _ => {
                return Some(rpc_error(
                    id,
                    -32601,
                    &format!("method not found: {method}"),
                ));
            }
        };

        Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result
        }))
    }

    fn dispatch_tool(&self, name: &str, args: &Value) -> Result<ToolOutput, String> {
        // Session management tools (per-OS-user scoped)
        match name {
            "list_sessions" => {
                let sessions = session::list_sessions();
                let active_id = session::active_session_id();
                return Ok(ToolOutput::text(json!({
                    "owner_user": session::current_username(),
                    "owner_uid": session::current_uid(),
                    "active_session_id": active_id,
                    "sessions": sessions,
                })));
            }
            "select_session" => {
                let selector = req_str(args, "session")?;
                let rec = session::select_session(selector)?;
                return Ok(ToolOutput::text(json!({
                    "selected": rec,
                    "note": "Active session switched for this OS user."
                })));
            }
            "rename_session" => {
                let new_name = req_str(args, "name")?;
                let selector = args.get("session").and_then(Value::as_str);
                let ws_hint = self.pinned_workspace.as_deref();
                let rec = session::rename_session(selector, ws_hint, new_name)?;
                return Ok(ToolOutput::text(json!({
                    "renamed": rec,
                    "note": format!("Session renamed to {:?}.", rec.name)
                })));
            }
            _ => {}
        }

        let ws = self.resolve_workspace(args)?;
        match name {
            "check_host_health" => {
                let requested_cores = args
                    .get("requested_cores")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let report = ws.host_health(requested_cores, None);
                Ok(ToolOutput::text(
                    serde_json::to_value(report).map_err(|e| e.to_string())?,
                ))
            }
            "inspect_workspace" => {
                let mut report = ws.inspect();
                report["os_user"] = json!({
                    "username": session::current_username(),
                    "uid": session::current_uid(),
                });
                report["active_session"] =
                    serde_json::to_value(session::active_session()).unwrap_or(Value::Null);
                Ok(ToolOutput::text(report))
            }
            "list_jobs" => {
                let jobs: Vec<_> = ws
                    .try_all_jobs()?
                    .iter()
                    .map(|j| ws.job_live_summary(j))
                    .collect();
                let (total, allocated, available) = ws.cpu_budget_status();
                Ok(ToolOutput::text(json!({
                    "workspace": ws.root.display().to_string(),
                    "owner_user": session::current_username(),
                    "cpu_budget": {
                        "total_cores": total,
                        "allocated_cores": allocated,
                        "available_cores": available,
                    },
                    "jobs": jobs,
                })))
            }
            "compare_jobs" => self.tool_compare_jobs(&ws, args),
            "get_schema" => self.tool_get_schema(args),
            "list_recipes" => Ok(ToolOutput::text(json!({
                "recipes": recipes::list(),
                "hint": "Call get_recipe(id) for full decision rules and example TOML inputs, or get_recipe('guide') for the general BAANDI agent guide."
            }))),
            "get_recipe" => self.tool_get_recipe(args),
            "validate_input" => self.tool_validate_input(&ws, args),
            "explain_input" => self.tool_explain_input(&ws, args),
            "preview_structure" => self.tool_preview_structure(&ws, args),
            "plan_job" => {
                session::verify_workspace_owner(&ws.root)?;
                self.tool_plan_job(&ws, args)
            }
            "start_job" => {
                session::verify_workspace_owner(&ws.root)?;
                let plan_id = req_str(args, "plan_id")?;
                let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
                Ok(ToolOutput::text(ws.start_job_from_plan(plan_id, force)?))
            }
            "fork_job" => {
                session::verify_workspace_owner(&ws.root)?;
                self.tool_fork_job(&ws, args)
            }
            "get_job_status" => self.tool_get_job_status(&ws, args),
            "diagnose_job" => {
                let job_id = req_str(args, "job_id")?;
                let job = ws
                    .try_find_job(job_id)?
                    .ok_or_else(|| format!("job {job_id:?} not found"))?;
                Ok(ToolOutput::text(ws.diagnose_job(&job)))
            }
            "get_job_results" => self.tool_get_job_results(&ws, args),
            "plan_policy_change" => {
                session::verify_workspace_owner(&ws.root)?;
                self.tool_plan_policy_change(&ws, args)
            }
            "apply_policy_change" => {
                session::verify_workspace_owner(&ws.root)?;
                let plan_id = req_str(args, "plan_id")?;
                Ok(ToolOutput::text(ws.apply_policy_plan(plan_id)?))
            }
            "control_job" => {
                session::verify_workspace_owner(&ws.root)?;
                self.tool_control_job(&ws, args)
            }
            _ => Err(format!("unknown tool: {name}")),
        }
    }

    fn tool_compare_jobs(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let filter_ids: Option<Vec<String>> =
            args.get("job_ids").and_then(Value::as_array).map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            });
        let include_plot = args
            .get("include_plot")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let all = ws.try_all_jobs()?;
        let selected: Vec<_> = match filter_ids {
            Some(ids) if !ids.is_empty() => {
                all.into_iter().filter(|j| ids.contains(&j.id)).collect()
            }
            _ => all,
        };
        let summaries: Vec<_> = selected.iter().map(|j| ws.job_live_summary(j)).collect();
        let min_energy = summaries
            .iter()
            .filter_map(|s| s.last_energy_ha)
            .fold(f64::INFINITY, f64::min);

        let rows: Vec<Value> = summaries
            .iter()
            .map(|s| {
                let delta_ev = s.last_energy_ha.and_then(|e| {
                    min_energy
                        .is_finite()
                        .then_some((e - min_energy) * 27.211_386_245_988)
                });
                json!({
                    "job_id": s.id,
                    "name": s.name,
                    "task": s.task,
                    "status": s.status,
                    "parent_job_id": s.parent_job_id,
                    "energy_ha": s.last_energy_ha,
                    "delta_e_ev": delta_ev,
                    "max_force_ha_bohr": s.last_max_force_ha_bohr,
                    "maps": s.maps,
                    "relax_steps": s.relax_steps,
                    "converged": s.converged,
                    "verified": s.verified,
                    "elapsed_s": s.elapsed_s,
                })
            })
            .collect();

        let png = if include_plot && !summaries.is_empty() {
            let entries: Vec<plot::CompareEntry> = summaries
                .iter()
                .map(|s| plot::CompareEntry {
                    label: format!("{} {}", s.id, s.name),
                    status: s.status.clone(),
                    energy_ha: s.last_energy_ha,
                    maps: s.maps,
                })
                .collect();
            Some(plot::render_job_comparison(
                "Workspace Job Comparison",
                &entries,
            ))
        } else {
            None
        };

        Ok(ToolOutput::text(json!({
            "workspace": ws.root.display().to_string(),
            "reference_min_energy_ha": min_energy.is_finite().then_some(min_energy),
            "comparisons": rows,
        }))
        .with_image(png))
    }

    fn tool_get_schema(&self, args: &Value) -> Result<ToolOutput, String> {
        let section = args.get("section").and_then(Value::as_str);
        let format = args.get("format").and_then(Value::as_str).unwrap_or("json");
        if format == "text" {
            let text = crate::config::schema::text(section)?;
            Ok(ToolOutput::text(json!({
                "section": section,
                "format": "text",
                "schema_text": text,
            })))
        } else {
            let schema = crate::config::schema::json_schema(section)?;
            Ok(ToolOutput::text(schema))
        }
    }

    fn tool_get_recipe(&self, args: &Value) -> Result<ToolOutput, String> {
        let id = req_str(args, "id")?;
        if id == "guide" {
            return Ok(ToolOutput::text(json!({
                "id": "guide",
                "skill_markdown": recipes::SKILL_MD,
                "agent_guide_markdown": recipes::AGENT_GUIDE_MD,
            })));
        }
        let recipe = recipes::get(id).ok_or_else(|| {
            let available: Vec<_> = recipes::list().into_iter().map(|r| r.id).collect();
            format!("unknown recipe {id:?}; available: {available:?} (or 'guide')")
        })?;
        Ok(ToolOutput::text(recipe))
    }

    fn tool_validate_input(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let (path, cleanup) = resolve_input_source(ws, args)?;
        let report = crate::config::preflight::inspect(&path);
        if cleanup {
            let _ = fs::remove_file(&path);
        }
        Ok(ToolOutput::text(report))
    }

    fn tool_explain_input(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let (path, cleanup) = resolve_input_source(ws, args)?;
        let text =
            fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let parsed = Config::parse_at(&text, &path);
        if cleanup {
            let _ = fs::remove_file(&path);
        }
        let cfg = parsed.map_err(|e| format!("parse config: {e}"))?;
        let prepared = cfg.prepare().map_err(|e| format!("prepare config: {e}"))?;
        let d = prepared.grid.dims();
        let summary = progress::summary(&cfg);
        Ok(ToolOutput::text(json!({
            "system": summary,
            "cell_volume_bohr3": prepared.cell.volume_bohr3(),
            "ecutwfc_ry": cfg.basis.ecutwfc_ry,
            "ecutwfc_ha": prepared.wavefunctions.cutoff().0,
            "plane_wave_count": prepared.wavefunctions.vectors().len(),
            "density_g_count": prepared.density.vectors().len(),
            "fft_dims": [d[0], d[1], d[2]],
            "fft_overridden": prepared.grid.overridden(),
            "grid_report": crate::grid_report(&cfg, &prepared),
        })))
    }

    fn tool_preview_structure(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let (path, cleanup) = resolve_input_source(ws, args)?;
        let is_toml = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("toml"));

        let (title, lat_bohr, atoms) = if is_toml {
            let text =
                fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let cfg = Config::parse_at(&text, &path).map_err(|e| format!("parse TOML: {e}"))?;
            let prep = cfg.prepare().map_err(|e| format!("prepare cell: {e}"))?;
            let lat = prep.cell.lattice_columns_bohr();
            let atoms: Vec<(String, [f64; 3])> = cfg
                .system
                .atoms
                .iter()
                .map(|a| {
                    let f = a.fractional;
                    (
                        a.species.clone(),
                        [
                            lat[0][0] * f[0] + lat[0][1] * f[1] + lat[0][2] * f[2],
                            lat[1][0] * f[0] + lat[1][1] * f[1] + lat[1][2] * f[2],
                            lat[2][0] * f[0] + lat[2][1] * f[1] + lat[2][2] * f[2],
                        ],
                    )
                })
                .collect();
            (format!("Structure: {}", cfg.system.name), lat, atoms)
        } else {
            // Wrap external structure file (POSCAR/extxyz) in a minimal [structure] config snippet
            // so BAANDI's exact native structure parser handles it!
            let escaped = path
                .display()
                .to_string()
                .replace('\\', "\\\\")
                .replace('"', "\\\"");
            let minimal_toml = format!(
                "[structure]\nfile = \"{escaped}\"\n[pseudopotentials]\n[basis]\necutwfc_ry = 10.0\nkpoints = [[0.0, 0.0, 0.0]]\n[xc]\nfunctional = \"pbe\"\n"
            );
            let dummy = ws.root.join(".baandi-struct-preview.tmp.toml");
            let cfg = Config::parse_at(&minimal_toml, &dummy)
                .map_err(|e| format!("parse structure {}: {e}", path.display()))?;
            let prep = cfg.prepare().map_err(|e| format!("prepare cell: {e}"))?;
            let lat = prep.cell.lattice_columns_bohr();
            let atoms: Vec<(String, [f64; 3])> = cfg
                .system
                .atoms
                .iter()
                .map(|a| {
                    let f = a.fractional;
                    (
                        a.species.clone(),
                        [
                            lat[0][0] * f[0] + lat[0][1] * f[1] + lat[0][2] * f[2],
                            lat[1][0] * f[0] + lat[1][1] * f[1] + lat[1][2] * f[2],
                            lat[2][0] * f[0] + lat[2][1] * f[1] + lat[2][2] * f[2],
                        ],
                    )
                })
                .collect();
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("structure");
            (format!("Structure: {name}"), lat, atoms)
        };
        if cleanup {
            let _ = fs::remove_file(&path);
        }

        const BOHR_TO_ANG: f64 = 0.529_177_210_903;
        let col_norm = |col: usize| {
            (lat_bohr[0][col].powi(2) + lat_bohr[1][col].powi(2) + lat_bohr[2][col].powi(2)).sqrt()
                * BOHR_TO_ANG
        };
        let lattice_vectors_angstrom: [[f64; 3]; 3] = [
            [
                lat_bohr[0][0] * BOHR_TO_ANG,
                lat_bohr[1][0] * BOHR_TO_ANG,
                lat_bohr[2][0] * BOHR_TO_ANG,
            ],
            [
                lat_bohr[0][1] * BOHR_TO_ANG,
                lat_bohr[1][1] * BOHR_TO_ANG,
                lat_bohr[2][1] * BOHR_TO_ANG,
            ],
            [
                lat_bohr[0][2] * BOHR_TO_ANG,
                lat_bohr[1][2] * BOHR_TO_ANG,
                lat_bohr[2][2] * BOHR_TO_ANG,
            ],
        ];
        let atoms_ang: Vec<Value> = atoms
            .iter()
            .map(|(sp, p)| {
                json!({
                    "species": sp,
                    "cartesian_angstrom": [p[0] * BOHR_TO_ANG, p[1] * BOHR_TO_ANG, p[2] * BOHR_TO_ANG],
                })
            })
            .collect();
        let png = plot::render_structure_preview(&title, lat_bohr, &atoms);
        Ok(ToolOutput::text(json!({
            "title": title,
            "atom_count": atoms.len(),
            "cell_lengths_angstrom": [col_norm(0), col_norm(1), col_norm(2)],
            "lattice_vectors_angstrom": lattice_vectors_angstrom,
            "atoms": atoms_ang,
        }))
        .with_image(Some(png)))
    }

    fn tool_plan_job(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let input_toml = req_str(args, "input_toml")?;
        let name = args.get("name").and_then(Value::as_str);
        let threads = args
            .get("threads")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
        let ranks = args
            .get("ranks")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(1);
        let parent_job_id = args
            .get("parent_job_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let depends_on = string_array(args, "depends_on");
        let tags = string_array(args, "tags");
        let note = args.get("note").and_then(Value::as_str).map(str::to_string);
        let include_preview = args
            .get("include_preview")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let (_plan, card, preview) = ws.create_job_plan(
            name,
            input_toml,
            threads,
            ranks,
            parent_job_id,
            depends_on,
            tags,
            note,
        )?;
        Ok(ToolOutput::text(card).with_image(if include_preview { preview } else { None }))
    }

    fn tool_fork_job(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let source_job_id = req_str(args, "source_job_id")?;
        let parent = ws
            .try_find_job(source_job_id)?
            .ok_or_else(|| format!("source_job_id {source_job_id:?} not found"))?;
        let override_toml = args.get("override_toml").and_then(Value::as_str);
        let new_task = args.get("new_task").and_then(Value::as_str);
        let from_relaxed = args
            .get("from_relaxed_geometry")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let name = args.get("name").and_then(Value::as_str);
        let depends_on = string_array(args, "depends_on");
        let note = args.get("note").and_then(Value::as_str).map(str::to_string);

        let forked_toml = ws.build_fork_toml(&parent, override_toml, new_task, from_relaxed)?;
        let (_plan, mut card, preview) = ws.create_job_plan(
            name.or(Some(&format!("{}-fork", parent.name))),
            &forked_toml,
            None,
            1,
            Some(parent.id),
            depends_on,
            vec!["fork".into()],
            note,
        )?;
        card["generated_input_toml"] = Value::String(forked_toml);
        Ok(ToolOutput::text(card).with_image(preview))
    }

    fn tool_get_job_status(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let job_id = req_str(args, "job_id")?;
        let include_plot = args
            .get("include_plot")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let job = ws
            .try_find_job(job_id)?
            .ok_or_else(|| format!("job {job_id:?} not found"))?;
        let summary = ws.job_live_summary(&job);
        let out_dir = ws.resolve_path(&job.output_dir);
        let prog_text = fs::read_to_string(out_dir.join(progress::FILE)).unwrap_or_default();
        let state = monitor::State::parse(&prog_text);
        let markers = ws.policy_markers(&job);
        let audit = steer::read_audit(&out_dir);

        let mut images = Vec::new();
        let mut plot_files = Vec::new();
        if include_plot {
            let plots_dir = out_dir.join("plots");
            let _ = fs::create_dir_all(&plots_dir);
            if !state.cycles.is_empty() {
                let png = plot::render_scf_convergence(
                    &format!("{} ({}) - SCF Convergence", job.id, job.name),
                    &state,
                    &markers,
                );
                let p = plots_dir.join("scf-convergence.png");
                let _ = fs::write(&p, &png);
                plot_files.push(p.display().to_string());
                images.push(png);
            }
            if !state.steps.is_empty() {
                let png = plot::render_relax_trajectory(
                    &format!("{} ({}) - Relaxation", job.id, job.name),
                    &state,
                );
                let p = plots_dir.join("relax-trajectory.png");
                let _ = fs::write(&p, &png);
                plot_files.push(p.display().to_string());
                images.push(png);
            }
        }

        let recent_maps: Vec<Value> = state
            .cycles
            .last()
            .map(|c| {
                c.maps
                    .iter()
                    .rev()
                    .take(8)
                    .rev()
                    .map(|m| {
                        json!({
                            "iteration": m.iteration,
                            "kind": m.kind,
                            "energy_ha": m.energy_ha,
                            "de_ha": m.de_ha,
                            "dr2_ry": m.dr2_ry,
                            "seconds": m.seconds,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let mut out = ToolOutput::text(json!({
            "job": summary,
            "recent_scf_maps": recent_maps,
            "recent_events": state.events.iter().rev().take(10).rev().map(|(t, e)| json!({"elapsed_s": t, "text": e})).collect::<Vec<_>>(),
            "control_audit": audit,
            "saved_plots": plot_files,
        }));
        out.images = images;
        Ok(out)
    }

    fn tool_get_job_results(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let job_id = req_str(args, "job_id")?;
        let include_plots = args
            .get("include_plots")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let job = ws
            .try_find_job(job_id)?
            .ok_or_else(|| format!("job {job_id:?} not found"))?;
        let summary = ws.job_live_summary(&job);
        let out_dir = ws.resolve_path(&job.output_dir);
        let results: Option<Value> = fs::read(out_dir.join("results.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok());
        let audit = steer::read_audit(&out_dir);

        let mut output_files = Vec::new();
        if let Ok(entries) = fs::read_dir(&out_dir) {
            for e in entries.flatten() {
                if let Some(n) = e.file_name().to_str() {
                    output_files.push(n.to_string());
                }
            }
            output_files.sort();
        }

        let mut images: Vec<Vec<u8>> = Vec::new();
        let mut fig_entries: Vec<(&'static str, Vec<u8>)> = Vec::new();
        if include_plots {
            let prog_text = fs::read_to_string(out_dir.join(progress::FILE)).unwrap_or_default();
            let state = monitor::State::parse(&prog_text);
            let markers = ws.policy_markers(&job);
            if !state.steps.is_empty() {
                fig_entries.push((
                    "Relaxation Trajectory",
                    plot::render_relax_trajectory(
                        &format!("{} ({}) - Final Relaxation", job.id, job.name),
                        &state,
                    ),
                ));
            } else if !state.cycles.is_empty() {
                fig_entries.push((
                    "SCF Convergence",
                    plot::render_scf_convergence(
                        &format!("{} ({}) - Final SCF", job.id, job.name),
                        &state,
                        &markers,
                    ),
                ));
            }
            if let Some((dists, bands, ticks, breaks, gap_ev)) = load_bands_data(&out_dir) {
                fig_entries.push((
                    "Electronic Band Structure",
                    plot::render_bands_plot(
                        &format!("{} ({}) - Band Structure", job.id, job.name),
                        &dists,
                        &bands,
                        &ticks,
                        &breaks,
                        gap_ev,
                    ),
                ));
            }
            if let Some((e_ev, dos, ef)) = load_dos_csv(&out_dir) {
                fig_entries.push((
                    "Density of States",
                    plot::render_dos_plot(
                        &format!("{} ({}) - DOS", job.id, job.name),
                        &e_ev,
                        &dos,
                        ef,
                    ),
                ));
            }
        }

        // Write a self-contained offline HTML report (zero CDN / external scripts).
        let html_path = out_dir.join("report.html");
        let summary_rows = vec![
            ("Job ID", summary.id.clone()),
            ("Name", summary.name.clone()),
            ("Task", summary.task.clone()),
            ("Status", summary.status.clone()),
            (
                "Total Energy (Ha)",
                summary
                    .last_energy_ha
                    .map_or_else(|| "-".into(), |e| format!("{e:.10}")),
            ),
            (
                "Max Force (Ha/Bohr)",
                summary
                    .last_max_force_ha_bohr
                    .map_or_else(|| "-".into(), |f| format!("{f:.6e}")),
            ),
            ("SCF Maps", summary.maps.to_string()),
            ("Relax Steps", summary.relax_steps.to_string()),
            (
                "Converged / Verified",
                format!("{:?} / {:?}", summary.converged, summary.verified),
            ),
            ("Elapsed (s)", format!("{:.2}", summary.elapsed_s)),
        ];
        let fig_refs: Vec<(&str, &[u8])> = fig_entries
            .iter()
            .map(|(cap, bytes)| (*cap, bytes.as_slice()))
            .collect();
        let html_report = plot::write_offline_html_report(
            &html_path,
            &format!("BAANDI Report: {} ({})", job.id, job.name),
            &summary_rows,
            &fig_refs,
            &audit,
        )
        .ok()
        .map(|()| html_path.display().to_string());

        for (_, png) in fig_entries {
            images.push(png);
        }

        let policy_provenance = results.as_ref().map(|res| {
            if res["steering"].is_object() {
                res["steering"].clone()
            } else {
                let policy = json!({
                    "mixing": res["scf"]["mixing"],
                    "threshold_ha": res["single_path"]["standard_threshold_ha"],
                    "verification": res["single_path"]["verification"],
                });
                json!({
                    "schema": "baandi-steering-provenance-1",
                    "policy_revision": 0,
                    "initial_policy": policy,
                    "effective_policy": policy,
                    "applied_policies": [],
                })
            }
        });

        let mut out = ToolOutput::text(json!({
            "job": summary,
            "results": results,
            "policy_provenance": policy_provenance,
            "output_files": output_files,
            "html_report": html_report,
            "control_audit": audit,
        }));
        out.images = images;
        Ok(out)
    }

    fn tool_plan_policy_change(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let job_id = req_str(args, "job_id")?;
        let reason = req_str(args, "reason")?;
        let action = steer::SteerAction::Policy {
            mixing_beta: args.get("mixing_beta").and_then(Value::as_f64),
            mixing_history: args
                .get("mixing_history")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()),
            threshold_ry: args.get("threshold_ry").and_then(Value::as_f64),
            verification: args.get("verification").and_then(Value::as_bool),
        };
        let (_plan, card) = ws.create_policy_plan(job_id, action, reason)?;
        Ok(ToolOutput::text(card))
    }

    fn tool_control_job(&self, ws: &Workspace, args: &Value) -> Result<ToolOutput, String> {
        let job_id = req_str(args, "job_id")?;
        let action_str = req_str(args, "action")?;
        let reason = args
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("requested via baandi mcp");
        let job = ws
            .try_find_job(job_id)?
            .ok_or_else(|| format!("job {job_id:?} not found"))?;
        let summary = ws.job_live_summary(&job);
        let action = match action_str {
            "pause" => steer::SteerAction::Pause,
            "resume" => steer::SteerAction::Resume,
            "cancel" => steer::SteerAction::Cancel,
            _ => return Err("action must be one of: pause, resume, cancel".into()),
        };

        // Queued jobs support immediate cancellation (with durable audit + worker exit) and reject pause/resume.
        if summary.status == "queued" {
            if matches!(action, steer::SteerAction::Cancel) {
                return Ok(ToolOutput::text(ws.cancel_queued_job(&job, reason)?));
            }
            return Err(format!(
                "job {job_id:?} is queued waiting on dependencies; only 'cancel' is supported while queued"
            ));
        }

        // Terminal, idle, legacy, or non-steerable (e.g. strict_oracle) jobs are rejected immediately.
        ws.check_steerable(&job, &summary)?;

        let out_dir = ws.resolve_path(&job.output_dir);
        let cmd_id = format!("ctrl-{job_id}-{}", summary.maps);
        let cmd = steer::new_command(
            cmd_id.clone(),
            None,
            "baandi-hi-user",
            reason,
            action.clone(),
        );
        let path = steer::enqueue(&out_dir, &cmd)?;

        Ok(ToolOutput::text(json!({
            "job_id": job_id,
            "command_id": cmd_id,
            "action": action_str,
            "reason": reason,
            "queued_to": path.display().to_string(),
            "note": "Queued for next safe point.",
        })))
    }

    /// Serve MCP over synchronous line-delimited stdio.
    pub fn serve_stdio(&mut self) -> io::Result<()> {
        self.serve_reader_writer(io::stdin().lock(), io::stdout().lock())
    }

    pub fn serve_reader_writer(
        &mut self,
        mut input: impl BufRead,
        mut output: impl Write,
    ) -> io::Result<()> {
        loop {
            let mut buf = Vec::new();
            let n = (&mut input)
                .take(MAX_FRAME_BYTES as u64 + 1)
                .read_until(b'\n', &mut buf)?;
            if n == 0 {
                return Ok(());
            }
            if n > MAX_FRAME_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "MCP frame exceeded maximum size",
                ));
            }
            let reply = match std::str::from_utf8(&buf) {
                Ok(text) if !text.trim().is_empty() => self.handle_frame(text),
                Ok(_) => None,
                Err(_) => Some(rpc_error(Value::Null, -32700, "invalid UTF-8")),
            };
            if let Some(resp) = reply {
                serde_json::to_writer(&mut output, &resp)?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
    }

    /// Bind a Streamable HTTP listener on `bind:port` (`port == 0` picks a free port).
    pub fn bind_http_listener(bind: &str, port: u16) -> io::Result<(TcpListener, u16)> {
        let addr = format!("{bind}:{port}");
        let listener = TcpListener::bind(&addr)?;
        let actual_port = listener.local_addr()?.port();
        Ok((listener, actual_port))
    }

    /// Serve MCP over an already-bound Streamable HTTP `TcpListener` with mandatory Bearer token.
    pub fn serve_listener(&mut self, listener: TcpListener, token: &str) -> io::Result<()> {
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let _ = self.handle_http_connection(stream, token);
                }
                Err(e) => eprintln!("http accept warning: {e}"),
            }
        }
        Ok(())
    }

    /// Serve MCP over Streamable HTTP (`bind:port`) with mandatory Bearer token.
    pub fn serve_http_on(&mut self, bind: &str, port: u16, token: &str) -> io::Result<()> {
        let (listener, _) = Self::bind_http_listener(bind, port)?;
        self.serve_listener(listener, token)
    }

    /// Serve MCP over localhost-only Streamable HTTP (`127.0.0.1:<port>`) with mandatory Bearer token.
    pub fn serve_http(&mut self, port: u16, token: &str) -> io::Result<()> {
        self.serve_http_on("127.0.0.1", port, token)
    }

    fn handle_http_connection(&mut self, stream: TcpStream, token: &str) -> io::Result<()> {
        let reader = stream.try_clone()?;
        self.handle_http_exchange(reader, stream, token)
    }

    /// Process a single HTTP/1.1 MCP request/response exchange over arbitrary `Read`/`Write` streams.
    pub fn handle_http_exchange(
        &mut self,
        input: impl Read,
        mut output: impl Write,
        token: &str,
    ) -> io::Result<()> {
        let mut reader = BufReader::new(input);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let parts: Vec<&str> = request_line.split_whitespace().collect();
        if parts.len() < 2 {
            return write_http(
                &mut output,
                400,
                "application/json",
                r#"{"error":"bad request"}"#,
            );
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_length: usize = 0;
        let mut auth_header = String::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if key == "content-length" {
                    content_length = val.parse().unwrap_or(0);
                } else if key == "authorization" {
                    auth_header = val.to_string();
                }
            }
        }

        if method == "OPTIONS" {
            return write_http(&mut output, 204, "text/plain", "");
        }
        if method == "GET" && path == "/health" {
            return write_http(
                &mut output,
                200,
                "application/json",
                r#"{"status":"ok","service":"baandi-mcp"}"#,
            );
        }

        let expected = format!("Bearer {token}");
        if !constant_time_eq(auth_header.as_bytes(), expected.as_bytes()) {
            return write_http(
                &mut output,
                401,
                "application/json",
                r#"{"error":"unauthorized: missing or invalid Bearer token"}"#,
            );
        }

        if method != "POST" || (path != "/mcp" && path != "/") {
            return write_http(
                &mut output,
                404,
                "application/json",
                r#"{"error":"POST /mcp expected"}"#,
            );
        }
        if content_length > MAX_FRAME_BYTES {
            return write_http(
                &mut output,
                413,
                "application/json",
                r#"{"error":"payload too large"}"#,
            );
        }

        let mut body = vec![0u8; content_length];
        reader.read_exact(&mut body)?;
        let body_str = String::from_utf8(body).unwrap_or_default();
        match self.handle_frame(&body_str) {
            Some(reply) => {
                let text = serde_json::to_string(&reply).unwrap_or_else(|_| "{}".into());
                write_http(&mut output, 200, "application/json", &text)
            }
            None => write_http(&mut output, 202, "application/json", "{}"),
        }
    }
}

fn write_http(
    stream: &mut impl Write,
    status: u16,
    content_type: &str,
    body: &str,
) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type, Mcp-Session-Id\r\n\
         Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing required string argument: {key}"))
}

fn string_array(args: &Value, key: &str) -> Vec<String> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn resolve_input_source(ws: &Workspace, args: &Value) -> Result<(PathBuf, bool), String> {
    if let Some(toml_str) = args.get("input_toml").and_then(Value::as_str) {
        let tmp = ws
            .root
            .join(format!(".baandi-mcp-tmp-{}.toml", std::process::id()));
        fs::write(&tmp, toml_str).map_err(|e| format!("write temp input: {e}"))?;
        return Ok((tmp, true));
    }
    if let Some(path_str) = args.get("path").and_then(Value::as_str) {
        let p = session::verify_path_within_workspace(&ws.root, Path::new(path_str))?;
        if !p.is_file() {
            return Err(format!("file not found: {}", p.display()));
        }
        return Ok((p, false));
    }
    Err("provide either 'input_toml' or 'path'".into())
}

type BandsPlotData = (
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<plot::BandTick>,
    Vec<usize>,
    Option<f64>,
);

fn load_bands_data(out_dir: &Path) -> Option<BandsPlotData> {
    let csv_text = fs::read_to_string(out_dir.join("bands.csv")).ok()?;
    let mut distances = Vec::new();
    let mut bands: Vec<Vec<f64>> = Vec::new();
    for line in csv_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("k_index") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        // Format from bands.rs: k_index,distance_inv_bohr,kx,ky,kz,band_1,band_2,...
        if cols.len() < 6 {
            continue;
        }
        let Ok(dist) = cols[1].trim().parse::<f64>() else {
            continue;
        };
        let nb = cols.len() - 5;
        if bands.is_empty() {
            bands.resize_with(nb, Vec::new);
        }
        if bands.len() != nb {
            continue;
        }
        distances.push(dist);
        for (bi, col) in cols[5..].iter().enumerate() {
            let e = col.trim().parse::<f64>().unwrap_or(f64::NAN);
            bands[bi].push(e);
        }
    }
    if distances.len() < 2 || bands.is_empty() {
        return None;
    }

    let mut ticks = Vec::new();
    if let Ok(lbl_text) = fs::read_to_string(out_dir.join("bands_labels.csv")) {
        for line in lbl_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("label") {
                continue;
            }
            let cols: Vec<&str> = trimmed.split(',').collect();
            if cols.len() >= 3
                && let Ok(dist) = cols[2].trim().parse::<f64>()
            {
                ticks.push(plot::BandTick {
                    distance: dist,
                    label: cols[0].trim().trim_matches('"').to_string(),
                });
            }
        }
    }

    let meta: Option<Value> = fs::read(out_dir.join("bands.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let breaks: Vec<usize> = meta
        .as_ref()
        .and_then(|m| m["path_break_indices"].as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect()
        })
        .unwrap_or_default();
    let gap_ev = meta.as_ref().and_then(|m| m["gap_ev"].as_f64());

    Some((distances, bands, ticks, breaks, gap_ev))
}

fn load_dos_csv(out_dir: &Path) -> Option<(Vec<f64>, Vec<f64>, Option<f64>)> {
    let csv_path = out_dir.join("dos.csv");
    let text = fs::read_to_string(&csv_path).ok()?;
    let mut energies = Vec::new();
    let mut dos = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("energy") {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() >= 2
            && let (Ok(e), Ok(d)) = (cols[0].trim().parse::<f64>(), cols[1].trim().parse::<f64>())
        {
            energies.push(e);
            dos.push(d);
        }
    }
    if energies.len() < 2 {
        return None;
    }
    let fermi_ev = fs::read(out_dir.join("results.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| {
            v["fermi_energy_ev"].as_f64().or_else(|| {
                v["fermi_energy_ha"]
                    .as_f64()
                    .map(|h| h * 27.211_386_245_988)
            })
        });
    Some((energies, dos, fermi_ev))
}

/// Generate a cryptographically random hex session token from OS entropy.
pub fn generate_session_token() -> String {
    let mut buf = [0u8; 24];
    if let Ok(mut f) = fs::File::open("/dev/urandom")
        && f.read_exact(&mut buf).is_ok()
    {
        let mut s = String::with_capacity(48);
        for b in buf {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        return s;
    }
    // Fallback using SHA-256 of timestamp + pid (never used on Unix with /dev/urandom).
    let seed = format!(
        "baandi-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    );
    crate::hi::workspace::sha256_hex(seed.as_bytes())[..48].to_string()
}

pub fn prompt_definitions() -> Value {
    json!([
        {
            "name": "rename",
            "description": "Rename the current BAANDI session (exposed as `/rename` or `/baandi:rename` in MCP clients).",
            "arguments": [
                {
                    "name": "name",
                    "description": "New human-readable session name (e.g. pt111-co-water).",
                    "required": true
                }
            ]
        },
        {
            "name": "sessions",
            "description": "List all active BAANDI sessions owned by the current OS user on this server.",
            "arguments": []
        }
    ])
}

fn get_prompt(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "rename" => {
            let new_name = req_str(args, "name")?;
            Ok(json!({
                "description": "Rename the current BAANDI session",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!("Rename the current BAANDI session to {new_name:?} by calling the `rename_session` tool with name={new_name:?}.")
                        }
                    }
                ]
            }))
        }
        "sessions" => Ok(json!({
            "description": "List active BAANDI sessions for the current OS user",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": "Call `list_sessions` and show all active BAANDI sessions belonging to my OS user."
                    }
                }
            ]
        })),
        _ => Err(format!("unknown prompt: {name}")),
    }
}

pub fn tool_definitions() -> Value {
    let ro = json!({"readOnlyHint": true, "destructiveHint": false, "idempotentHint": true});
    let rw = json!({"readOnlyHint": false, "destructiveHint": false, "idempotentHint": false});
    let ctrl = json!({"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false});

    json!([
        {
            "name": "list_sessions",
            "description": "List all active `baandi hi` sessions belonging strictly to the current OS user on this server.",
            "annotations": ro,
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "select_session",
            "description": "Switch the active BAANDI session (and workspace) by session name or session_id for the current OS user.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "required": ["session"],
                "properties": {
                    "session": { "type": "string", "description": "Session name or session_id from list_sessions." }
                }
            }
        },
        {
            "name": "rename_session",
            "description": "Rename the current (or specified) BAANDI session (handles `/rename <name>`).",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "New human-readable session name (1-64 chars)." },
                    "session": { "type": "string", "description": "Optional target session name or ID; defaults to active session." }
                }
            }
        },
        {
            "name": "check_host_health",
            "description": "Check whether this host/server is currently healthy enough to launch a DFT calculation (CPU cores, load average, available RAM, swap usage, workspace free disk space, and active BAANDI jobs).",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "requested_cores": { "type": "integer", "minimum": 0, "description": "Optional core count planned for the next job." },
                    "session": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "inspect_workspace",
            "description": "Scan the active BAANDI workspace for structure files (POSCAR/CIF/XYZ), UPF pseudopotentials, managed and pre-existing legacy runs, and CPU budget.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "session": { "type": "string", "description": "Optional session name or ID owned by current OS user." },
                    "workspace": { "type": "string", "description": "Optional explicit workspace directory path." }
                }
            }
        },
        {
            "name": "list_jobs",
            "description": "List all managed and auto-discovered legacy BAANDI jobs with live status, lineage, and CPU allocation.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "compare_jobs",
            "description": "Compare multiple jobs (energies, dE in eV, forces, convergence, elapsed time) and optionally return a visual comparison PNG chart.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "job_ids": { "type": "array", "items": { "type": "string" }, "description": "Job IDs to compare; omit to compare all workspace jobs." },
                    "include_plot": { "type": "boolean", "default": true },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "get_schema",
            "description": "Return the machine-readable BAANDI input TOML schema (every supported key, unit, default, and constraint).",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "section": { "type": "string", "description": "Optional top-level TOML section name (e.g. 'scf', 'relax', 'solvation')." },
                    "format": { "type": "string", "enum": ["json", "text"], "default": "json" }
                }
            }
        },
        {
            "name": "list_recipes",
            "description": "List bundled BAANDI workflow recipes (insulator, metal, magnetic, molecule, slab, relax, cell-relax, bands-dos, solvation/GC-DFT/QMMM, RPA, cRPA).",
            "annotations": ro,
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "get_recipe",
            "description": "Retrieve a bundled recipe card (physical decision guide + validated TOML templates) or 'guide' for the full BAANDI agent guide.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string", "description": "Recipe ID from list_recipes, or 'guide'." }
                }
            }
        },
        {
            "name": "validate_input",
            "description": "Run BAANDI's deterministic preflight validator on an input_toml string or file path without starting SCF.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input_toml": { "type": "string" },
                    "path": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "explain_input",
            "description": "Resolve and explain cell volume, basis cutoffs, plane-wave counts, FFT grid, and physical settings of an input.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input_toml": { "type": "string" },
                    "path": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "preview_structure",
            "description": "Return resolved crystal lattice vectors and atomic Cartesian coordinates (Angstrom) for client-side VMD/VESTA-grade 3D rendering (3Dmol.js/Three.js), plus an offline 3-view orthogonal PNG fallback, from a TOML input or POSCAR/extxyz file.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input_toml": { "type": "string" },
                    "path": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "plan_job",
            "description": "Phase 1 of launching a job: validate input_toml, check CPU budget and depends_on, render structure preview PNG, and create a plan_id without executing.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["input_toml"],
                "properties": {
                    "name": { "type": "string" },
                    "input_toml": { "type": "string" },
                    "threads": { "type": "integer", "minimum": 1 },
                    "ranks": { "type": "integer", "minimum": 1, "default": 1 },
                    "parent_job_id": { "type": "string" },
                    "depends_on": { "type": "array", "items": { "type": "string" } },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "note": { "type": "string" },
                    "include_preview": { "type": "boolean", "default": true },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "start_job",
            "description": "Phase 2: consume a validated plan_id, check host health, materialize runs/NNN-name/input.toml, and spawn a detached non-blocking background worker.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "required": ["plan_id"],
                "properties": {
                    "plan_id": { "type": "string" },
                    "force": { "type": "boolean", "default": false, "description": "Override an 'overloaded' host health block only with explicit user confirmation." },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "fork_job",
            "description": "Create a new validated job plan forked from an existing managed or legacy job, optionally switching task, applying TOML overrides, or inheriting relaxed geometry.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["source_job_id"],
                "properties": {
                    "source_job_id": { "type": "string" },
                    "name": { "type": "string" },
                    "new_task": { "type": "string" },
                    "override_toml": { "type": "string", "description": "TOML table overrides merged onto the parent input." },
                    "from_relaxed_geometry": { "type": "boolean", "default": false },
                    "depends_on": { "type": "array", "items": { "type": "string" } },
                    "note": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "get_job_status",
            "description": "Read live or final job status from progress.jsonl and optionally render SCF convergence and relaxation trajectory PNG plots directly in chat.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["job_id"],
                "properties": {
                    "job_id": { "type": "string" },
                    "include_plot": { "type": "boolean", "default": true },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "diagnose_job",
            "description": "Analyze progress.jsonl for SCF oscillation, stalls, fixed-occupation gap warnings, or ionic force plateaus and recommend safe-point tuning or forking.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["job_id"],
                "properties": {
                    "job_id": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "get_job_results",
            "description": "Read verified final results.json, control audit records, output file list, and render final SCF/relax/DOS PNG charts.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["job_id"],
                "properties": {
                    "job_id": { "type": "string" },
                    "include_plots": { "type": "boolean", "default": true },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "plan_policy_change",
            "description": "Phase 1 of mid-flight steering: validate a safe-point policy patch (mixing_beta, mixing_history, threshold_ry tighten-only, verification) for a running job and return a plan_id.",
            "annotations": ro,
            "inputSchema": {
                "type": "object",
                "required": ["job_id", "reason"],
                "properties": {
                    "job_id": { "type": "string" },
                    "mixing_beta": { "type": "number" },
                    "mixing_history": { "type": "integer", "minimum": 1, "maximum": 64 },
                    "threshold_ry": { "type": "number" },
                    "verification": { "type": "boolean" },
                    "reason": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "apply_policy_change",
            "description": "Phase 2 of mid-flight steering: queue an approved policy plan_id to the running worker's steer.jsonl for safe-point application and audit logging.",
            "annotations": rw,
            "inputSchema": {
                "type": "object",
                "required": ["plan_id"],
                "properties": {
                    "plan_id": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        },
        {
            "name": "control_job",
            "description": "Send a safe-point lifecycle control (pause, resume, cancel) to a running or queued job.",
            "annotations": ctrl,
            "inputSchema": {
                "type": "object",
                "required": ["job_id", "action"],
                "properties": {
                    "job_id": { "type": "string" },
                    "action": { "type": "string", "enum": ["pause", "resume", "cancel"] },
                    "reason": { "type": "string" },
                    "workspace": { "type": "string" }
                }
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_handshake_lists_tools_and_inspects_workspace() {
        let root = std::env::temp_dir().join(format!("baandi-mcp-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let mut srv = McpServer::new(Some(root.clone()), false);

        let init = srv
            .handle_frame(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}"#)
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], PROTOCOL_VERSION);

        assert!(
            srv.handle_frame(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .is_none()
        );

        let list = srv
            .handle_frame(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 22);

        let prompts = srv
            .handle_frame(r#"{"jsonrpc":"2.0","id":20,"method":"prompts/list","params":{}}"#)
            .unwrap();
        assert_eq!(prompts["result"]["prompts"][0]["name"], "rename");

        let insp = srv
            .handle_frame(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"inspect_workspace","arguments":{}}}"#)
            .unwrap();
        assert_eq!(insp["result"]["isError"], json!(false));

        let rec = srv
            .handle_frame(r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_recipe","arguments":{"id":"scf-insulator"}}}"#)
            .unwrap();
        assert_eq!(rec["result"]["isError"], json!(false));

        let _ = fs::remove_dir_all(&root);
    }
}
