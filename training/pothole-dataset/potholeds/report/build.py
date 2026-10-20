"""zones.csv, zones.geojson and report.html over every scanned video in work/scan (pure python)."""
from __future__ import annotations

import html
import json
from pathlib import Path

from ..common.io import read_json, read_jsonl, write_csv, write_json
from ..common.paths import fmt_t

ZONE_FIELDS = ["video_id", "video", "zone", "t_start", "t_end", "start", "end", "duration_s", "frames", "hit_frames",
               "boxes", "hit_ratio", "mean_p", "max_p", "boxes_per_min", "score", "lat_start", "lon_start",
               "lat_end", "lon_end", "mean_speed_kmh"]


def load_scans(scan_dir: Path) -> list[dict]:
    out = []
    for zf in sorted(Path(scan_dir).glob("*/zones.json")):
        d = read_json(zf, {})
        if d and d.get("meta"):
            d["dir"] = zf.parent.name
            out.append(d)
    return out


def zones_geojson(scans: list[dict]) -> dict:
    feats = []
    for sc in scans:
        m = sc["meta"]
        for z in sc["zones"]:
            props = {k: z.get(k) for k in ZONE_FIELDS if k in z}
            props.update(video_id=m["video_id"], video=m["video"], start=fmt_t(z["t_start"]), end=fmt_t(z["t_end"]))
            path = z.get("path") or []
            if len(path) >= 2 and path[0] != path[-1]:
                geom = {"type": "LineString", "coordinates": path}
            elif path:
                geom = {"type": "Point", "coordinates": path[0]}
            else:
                geom = None
            feats.append({"type": "Feature", "geometry": geom, "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def zone_rows(scans: list[dict]) -> list[dict]:
    rows = []
    for sc in scans:
        m = sc["meta"]
        for z in sc["zones"]:
            r = {k: z.get(k) for k in ZONE_FIELDS}
            r.update(video_id=m["video_id"], video=m["video"], start=fmt_t(z["t_start"]), end=fmt_t(z["t_end"]))
            rows.append(r)
    return rows


def _track(scan_dir: Path, sc: dict, every: int = 5) -> list[list[float]]:
    tl = scan_dir / sc["dir"] / "timeline.jsonl"
    if not tl.exists():
        return []
    pts = [[s["lat"], s["lon"]] for s in read_jsonl(tl)[::every] if s.get("lat") is not None]
    return pts


def _timeline(scan_dir: Path, sc: dict, bins: int = 600) -> list[list[float]]:
    """Downsampled [t, hits, raw] for the per-video sparkline."""
    tl = scan_dir / sc["dir"] / "timeline.jsonl"
    if not tl.exists():
        return []
    ss = read_jsonl(tl)
    if not ss:
        return []
    k = max(1, len(ss) // bins)
    out = []
    for i in range(0, len(ss), k):
        ch = ss[i:i + k]
        out.append([ch[0]["t"], max(s["hits"] for s in ch), max(s.get("raw", 0) for s in ch)])
    return out


def build(scan_dir: Path) -> dict:
    scan_dir = Path(scan_dir)
    scans = load_scans(scan_dir)
    rows = zone_rows(scans)
    write_csv(scan_dir / "zones.csv", rows, ZONE_FIELDS)
    write_json(scan_dir / "zones.geojson", zones_geojson(scans), indent=None)
    data = []
    for sc in scans:
        m = sc["meta"]
        data.append({"meta": {k: m.get(k) for k in ("video_id", "video", "status", "skip_reason", "duration_s",
                                                     "samples", "hit_frames", "kept_boxes", "gps_fixes", "zones",
                                                     "zone_seconds", "clean_segments", "clean_seconds", "step_s",
                                                     "models", "precheck", "width", "height", "proc_height")},
                     "dir": sc["dir"],
                     "zones": [{k: v for k, v in z.items() if k != "path"} | {"path": z.get("path", [])}
                               for z in sc["zones"]],
                     "track": _track(scan_dir, sc), "timeline": _timeline(scan_dir, sc)})
    (scan_dir / "report.html").write_text(render_html(data))
    return {"videos": len(scans), "zones": len(rows), "report": str(scan_dir / "report.html")}


def render_html(data: list[dict]) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.replace("/*DATA*/null", payload)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pothole Zone Scan</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1d2330;--mut:#667085;--line:#e3e6ea;--hi:#d92d20;--mid:#f79009;--lo:#12b76a;--acc:#2e90fa}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--fg:#e8eaee;--mut:#98a2b3;--line:#2c3340}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:20px 24px 8px}h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:0 0 8px}.mut{color:var(--mut)}
main{padding:0 24px 40px;max-width:1400px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}
table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.03em}td.n{text-align:right;font-variant-numeric:tabular-nums}
#map{height:460px;border-radius:8px}.thumbs img{width:240px;border-radius:6px;margin:0 6px 6px 0;border:1px solid var(--line)}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;border:1px solid var(--line)}
.skipped{color:var(--mut)}.score{font-weight:600}svg.spark{width:100%;height:70px;display:block}
.wrap{overflow-x:auto}a{color:var(--acc)}
</style></head><body>
<header><h1>Pothole zone scan</h1><div class="mut">Old detector + classifier v1 with road and size rules, on sampled frames. Degraded zone = 10 s windows dense in kept boxes. Grey = scan only, red/orange/green = zone score.</div></header>
<main>
<div class="card"><h2>Videos</h2><div class="wrap"><table id="vids"></table></div></div>
<div class="card"><h2>Map</h2><div id="map"></div><div class="mut" id="mapnote"></div></div>
<div id="per"></div>
</main>
<script>
const DATA=/*DATA*/null;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const ft=t=>{if(t==null)return'-';t=Math.round(t);const h=Math.floor(t/3600),m=Math.floor(t/60)%60,s=t%60;return(h?h+':':'')+String(m).padStart(2,'0')+':'+String(s).padStart(2,'0')};
const col=s=>s>=0.25?'#d92d20':s>=0.12?'#f79009':'#12b76a';
let vt='<tr><th>video</th><th>status</th><th>duration</th><th>frames</th><th>hit frames</th><th>GPS fixes</th><th>zones</th><th>zone time</th><th>clean time</th></tr>';
for(const v of DATA){const m=v.meta;vt+=`<tr class="${m.status==='skipped'?'skipped':''}"><td><a href="#v-${esc(m.video_id)}">${esc(m.video)}</a></td><td>${m.status==='skipped'?'<span class="tag">skipped</span> '+esc(m.skip_reason):'scanned'}</td><td class="n">${ft(m.duration_s)}</td><td class="n">${m.samples??'-'}</td><td class="n">${m.hit_frames??'-'}</td><td class="n">${m.gps_fixes??'-'}</td><td class="n">${m.zones??0}</td><td class="n">${ft(m.zone_seconds)}</td><td class="n">${ft(m.clean_seconds)}</td></tr>`}
document.getElementById('vids').innerHTML=vt;
function spark(v){const tl=v.timeline;if(!tl.length)return'';const T=v.meta.duration_s||tl[tl.length-1][0]||1,mx=Math.max(1,...tl.map(x=>x[2]));
let s=`<svg class="spark" viewBox="0 0 1000 70" preserveAspectRatio="none">`;for(const z of v.zones){s+=`<rect x="${z.t_start/T*1000}" y="0" width="${Math.max(2,(z.t_end-z.t_start)/T*1000)}" height="70" fill="${col(z.score)}" opacity=".18"/>`}
for(const [t,h,r] of tl){const x=t/T*1000;if(r)s+=`<line x1="${x}" x2="${x}" y1="70" y2="${70-r/mx*60}" stroke="#98a2b3" stroke-width="1.5"/>`;if(h)s+=`<line x1="${x}" x2="${x}" y1="70" y2="${70-h/mx*60}" stroke="#d92d20" stroke-width="2"/>`}
return s+'</svg><div class="mut">red = kept boxes per frame, grey = all on-road detector boxes, shaded = zones (0 → '+ft(T)+')</div>'}
let per='';for(const v of DATA){const m=v.meta;per+=`<div class="card" id="v-${esc(m.video_id)}"><h2>${esc(m.video)}</h2>`;
if(m.status==='skipped'){per+=`<div class="mut">Skipped: ${esc(m.skip_reason)}</div></div>`;continue}
per+=`<div class="mut">${esc(m.models)} · every ${m.step_s}s · ${m.width}x${m.height}${m.proc_height!==m.height?' (stretched to '+m.proc_height+' rows)':''}</div>`+spark(v);
if(!v.zones.length){per+='<p>No degraded zone.</p></div>';continue}
per+='<div class="wrap"><table><tr><th>#</th><th>time</th><th>dur.</th><th>hit frames</th><th>boxes</th><th>mean P</th><th>score</th><th>GPS start → end</th><th>thumbnails</th></tr>';
for(const z of v.zones){const g=z.lat_start!=null?`${z.lat_start.toFixed(5)}, ${z.lon_start.toFixed(5)}<br>${z.lat_end.toFixed(5)}, ${z.lon_end.toFixed(5)}`:'<span class="mut">no GPS</span>';
per+=`<tr><td>${z.zone}</td><td>${ft(z.t_start)}–${ft(z.t_end)}</td><td class="n">${Math.round(z.duration_s)}s</td><td class="n">${z.hit_frames}/${z.frames}</td><td class="n">${z.boxes}</td><td class="n">${z.mean_p.toFixed(2)}</td><td class="n score" style="color:${col(z.score)}">${z.score.toFixed(2)}</td><td>${g}</td><td class="thumbs">${(z.thumbs||[]).map(t=>`<a href="${esc(v.dir+'/'+t)}"><img loading="lazy" src="${esc(v.dir+'/'+t)}"></a>`).join('')}</td></tr>`}
per+='</table></div></div>'}
document.getElementById('per').innerHTML=per;
try{const map=L.map('map');L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'}).addTo(map);
const all=[];for(const v of DATA){if(v.track.length>1){L.polyline(v.track,{color:'#98a2b3',weight:3,opacity:.8}).addTo(map).bindTooltip(v.meta.video);all.push(...v.track)}
for(const z of v.zones){const p=(z.path||[]).map(c=>[c[1],c[0]]);if(!p.length)continue;all.push(...p);
const pop=`<b>${esc(v.meta.video)}</b><br>zone ${z.zone}: ${ft(z.t_start)}–${ft(z.t_end)}<br>score ${z.score.toFixed(2)}, ${z.boxes} boxes`+(z.thumbs&&z.thumbs[0]?`<br><img src="${esc(v.dir+'/'+z.thumbs[0])}" width="220">`:'');
(p.length>1?L.polyline(p,{color:col(z.score),weight:7}):L.circleMarker(p[0],{radius:8,color:col(z.score),fillOpacity:.8})).addTo(map).bindPopup(pop)}}
if(all.length)map.fitBounds(all,{padding:[20,20]});else{map.setView([5.5,11],7);document.getElementById('mapnote').textContent='No GPS positions read.'}}
catch(e){console.error(e);document.getElementById('map').outerHTML='<div class="mut">Map unavailable ('+esc(e.message)+' - Leaflet is loaded from unpkg.com). zones.geojson can be opened in geojson.io / QGIS.</div>'}
</script></body></html>
"""
