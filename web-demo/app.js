"use strict";
const el = id => document.getElementById(id);
const canvas = el("plot"), ctx = canvas.getContext("2d");
const calibrationControls = el("calibration-controls");
const methods = {knn:"KNN", lmnn:"LMNN", klmnn:"Kernel LMNN", knfst:"KNFST",
  kpca:"Kernel PCA", osvm:"One-class SVM", mcsvm:"Multiclass SVM"};
const radiusMethods = new Set(["knn", "lmnn", "klmnn"]);
const integerParameters = new Set(["n_neighbors", "degree", "min_neighbors", "lmnn_neighbors", "max_iter"]);
const hues = [226, 23, 167, 312, 48, 267];
const hue = label => hues[label - 1] ?? (label * 137.5) % 360;
const pointColor = label => `hsl(${hue(label)} 79% 56%)`;
const regionColor = label => `hsl(${hue(label)} 40% 63% / 48%)`;
const noveltyColor = "rgb(218 222 230 / 55%)";
const unassignedColor = "rgb(137 152 172 / 52%)";
const work = {};
const viewport = {left: 0, top: 0, zoom: 1};
const maxZoom = 8;
let pan = null;
let config, data, token, raster, mode="add", version=0, pending=false;
let appliedThreshold = null;
let plane, rasterBounds;
let resizeTimer, resizePending = false;

function moveViewport(left, top) {
  const limit = 1 - 1 / viewport.zoom;
  viewport.left = Math.max(0, Math.min(limit, left));
  viewport.top = Math.max(0, Math.min(limit, top));
}

function setZoom(value, u = 0.5, v = 0.5) {
  if (!config) return;
  const zoom = Math.min(maxZoom, Math.max(1, value));
  const shift = 1 / viewport.zoom - 1 / zoom;
  viewport.zoom = zoom;
  moveViewport(viewport.left + u * shift, viewport.top + v * shift);
  el("zoom-out").disabled = zoom === 1;
  el("zoom-reset").disabled = zoom === 1;
  el("zoom-in").disabled = zoom === maxZoom;
  el("zoom-reset").textContent = Math.round(zoom * 100) + "%";
  draw();
}

function plotPosition(event, rect) {
  return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
}

function axisTicks(lower, upper, step) {
  const values = [];
  for (let i = Math.ceil(lower / step); i * step <= upper; i++) values.push(i * step);
  return values;
}
function status(message, error=false) {
  el("status").textContent=message;
  el("status").classList.toggle("error",error);
}
function controls() {
  el("apply").disabled=el("cut").disabled=!token || pending;
  el("train").disabled=pending || !data || !data.points.length;
  el("grid-height").disabled = pending || !config?.gridHeights?.length;
}
function invalidate() {
  version++;
  token=null; raster=null; appliedThreshold=null; el("cut").value="";
  clearTimeout(resizeTimer);
  resizePending = false;
  controls(); status("Ready to train"); draw();
}
function classList() {
  const active=el("active"), old=active.value;
  active.replaceChildren();
  for(let c=1;c<=data.classes;c++) active.add(new Option("Class "+c,c));
  active.value=Math.min(Number(old)||1,data.classes);
  el("classes").value=data.classes;
}
function field(key,title,value,options) {
  const wrap=document.createElement("div"), label=document.createElement("label");
  const input=document.createElement(options?"select":"input");
  const decimal = !options && !integerParameters.has(key);
  label.htmlFor=input.id="param-"+key; label.textContent=title;
  if(options) for(const [v,t] of options) input.add(new Option(t,v));
  else {
    input.type = "number";
    input.step = decimal ? "0.01" : "1";
    if (decimal) input.defaultValue = value;
  }
  input.value=value; input.dataset.key=key; wrap.append(label,input);el("params").append(wrap);
  input.oninput = () => {
    if (decimal && Number.isFinite(input.valueAsNumber)) input.defaultValue = input.value;
    if (key === "kernel") kernelFields();
    invalidate();
  };
}
function kernelFields() {
  const poly=el("param-kernel").value==="poly";
  el("param-degree").parentElement.hidden=!poly;
  el("param-kernel_width").parentElement.hidden=poly;
}
function parameters() {
  const m=el("method").value, preset=config.presets[el("dataset").value]?.[m] || {};
  const usesRadius = radiusMethods.has(m);
  const params = el("params");
  params.replaceChildren();
  if (usesRadius) {
    field("n_neighbors","Neighbors (K)",preset.n_neighbors ?? 2);
    field("min_neighbors","Minimum (κ)",preset.min_neighbors ?? 1);
    if (m !== "knn") field("lmnn_neighbors","Target neighbors",3);
    params.append(calibrationControls);
  }
  if(!["knn","lmnn"].includes(m)){
    field("kernel","Kernel",preset.kernel || "gaussian",[["gaussian","Gaussian"],["poly","Polynomial"]]);
    field("degree","Degree",preset.degree ?? 2);
    field("kernel_width","Kernel width",preset.kernel_width ?? 1);
    kernelFields();
  }
  if(["kpca","klmnn"].includes(m)) field("reduction_ratio","Retained variance",preset.reduction_ratio ?? (m==="kpca"?.9:1));
  if(m==="osvm") field("nu","Nu (ν)",.5);
  if(m==="mcsvm") field("C","Penalty (C)",1);
  if (!usesRadius) params.append(calibrationControls);
  el("cutLabel").textContent=({kpca:"Reconstruction error cutoff",knfst:"Centroid distance multiplier",
    osvm:"Decision score cutoff",mcsvm:"Minimum class probability"})[m] || "Class radius multiplier";
  const cut = el("cut");
  if (usesRadius) cut.min = "0.01";
  else cut.removeAttribute("min");
  invalidate();
}
function selectDataset() {
  const name=el("dataset").value;
  data=work[name] ||= {classes:name==="custom"?2:3,points:(config.datasets[name]||[]).map(p=>p.slice())};
  classList();parameters();
  resizePlot();
}

function testingGrid() {
  const height = Number(el("grid-height").value);
  const width = Math.max(1, Math.min(config.maxGridWidth, Math.round(height * plane.aspect)));
  return {width, height, xLimit: plane.xLimit, yLimit: plane.yLimit};
}

function scheduleGridResize() {
  if (!resizePending || pending || !token || !config.adaptiveGrid) return;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (pending || !token) return;
    resizePending = false;
    request(false, true);
  }, 220);
}

function resizePlot() {
  if (!data) return;
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * dpr), pixelsHigh = Math.round(height * dpr);
  if (canvas.width !== pixelsWide) canvas.width = pixelsWide;
  if (canvas.height !== pixelsHigh) canvas.height = pixelsHigh;

  const aspect = width / height;
  let {xLimit, yLimit} = config;
  if (config.adaptiveGrid) {
    for (const [x, y] of data.points) {
      xLimit = Math.max(xLimit, Math.abs(x));
      yLimit = Math.max(yLimit, Math.abs(y));
    }
    xLimit = Math.min(Math.max(xLimit, yLimit * aspect),
      config.maxCoordinate * Math.min(1, aspect));
    yLimit = xLimit / aspect;
  }
  const changed = !plane || plane.xLimit !== xLimit || plane.yLimit !== yLimit;
  if (changed && plane) {
    const halfSpan = 0.5 / viewport.zoom;
    const x = (2 * (viewport.left + halfSpan) - 1) * plane.xLimit;
    const y = (1 - 2 * (viewport.top + halfSpan)) * plane.yLimit;
    moveViewport((x / xLimit + 1) / 2 - halfSpan, (1 - y / yLimit) / 2 - halfSpan);
  }
  plane = {aspect, xLimit, yLimit};
  if (config.adaptiveGrid) {
    for (const [i, option] of [...el("grid-height").options].entries()) {
      const rows = Number(option.value);
      const columns = Math.max(1, Math.min(config.maxGridWidth, Math.round(rows * aspect)));
      option.textContent = `${i + 1}× · ${columns} × ${rows}`;
    }
  }
  if (changed && (token || pending)) {
    resizePending = true;
    scheduleGridResize();
  }
  draw();
}
function draw() {
  if (!plane) return;
  const {width, height} = canvas.getBoundingClientRect();
  if (width === 0 || height === 0) return;
  ctx.resetTransform();
  const {left, top, zoom} = viewport;
  const {xLimit, yLimit} = plane;
  const px = x => ((x / xLimit + 1) / 2 - left) * width * zoom;
  const py = y => ((1 - y / yLimit) / 2 - top) * height * zoom;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  if (raster) {
    ctx.imageSmoothingEnabled = false;
    const x = px(-rasterBounds.xLimit), y = py(rasterBounds.yLimit);
    ctx.drawImage(raster, x, y, px(rasterBounds.xLimit) - x, py(-rasterBounds.yLimit) - y);
  }
  ctx.font = "12px monospace";
  ctx.lineJoin = "round";
  const label = (text, x, y) => {
    ctx.strokeStyle = "#f9fafc";
    ctx.lineWidth = 4;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = "#4d576c";
    ctx.fillText(text, x, y);
  };
  const step = 2 ** Math.round(Math.log2(88 * xLimit / (width * zoom)));
  const xMin = (2 * left - 1) * xLimit;
  const xMax = (2 * (left + 1 / zoom) - 1) * xLimit;
  const yMax = (1 - 2 * top) * yLimit;
  const yMin = (1 - 2 * (top + 1 / zoom)) * yLimit;
  ctx.textAlign = "center";
  for (const tick of axisTicks(xMin, xMax, step)) {
    ctx.strokeStyle = tick === 0 ? "#53628680" : "#66768e33";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px(tick), 0);
    ctx.lineTo(px(tick), height);
    ctx.stroke();
    if (px(tick) > 25 && px(tick) < width - 25) label(tick, px(tick), height - 12);
  }
  ctx.textAlign = "left";
  for (const tick of axisTicks(yMin, yMax, step)) {
    ctx.strokeStyle = tick === 0 ? "#53628680" : "#66768e33";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, py(tick));
    ctx.lineTo(width, py(tick));
    ctx.stroke();
    if (py(tick) > 25 && py(tick) < height - 25) label(tick, 12, py(tick) + 5);
  }
  ctx.textAlign = "left";
  label("y", 12, 20);
  ctx.textAlign = "right";
  label("x", width - 12, height - 12);
  const radius = Math.min(4.5, Math.max(1.8, width / 145));
  for(const [x,y,c] of data.points){
    ctx.fillStyle = pointColor(c);
    ctx.beginPath();
    const a = px(x), b = py(y);
    if (c % 3 === 1) ctx.arc(a, b, radius, 0, 2 * Math.PI);
    else if (c % 3 === 2) ctx.rect(a - radius, b - radius, 2 * radius, 2 * radius);
    else {
      ctx.moveTo(a, b - 1.2 * radius);
      ctx.lineTo(a + radius, b + radius);
      ctx.lineTo(a - radius, b + radius);
      ctx.closePath();
    }
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 0.65 * radius;
    ctx.stroke();
    ctx.fill();
    ctx.strokeStyle = "#182133";
    ctx.lineWidth = 0.35 * radius;
    ctx.stroke();
  }
  const legend=el("legend");legend.replaceChildren();
  function key(label,fill,shape){
    const tag=document.createElement("span"), dot=document.createElement("i");
    dot.style.background=fill;
    dot.className = shape === undefined ? "legend-region" : "legend-swatch";
    if(shape!==undefined && shape!==1) dot.style.borderRadius="0";
    if(shape===0) dot.style.clipPath="polygon(50% 0,100% 100%,0 100%)";
    tag.append(dot,label);legend.append(tag);
  }
  for(let c=1;c<=data.classes;c++) key("Class "+c,pointColor(c),c%3);
  if (el("method").value === "kpca") key("Accepted · unassigned", unassignedColor);
  key("Novel", noveltyColor);
  el("total").textContent=data.points.length+" points";
}
new ResizeObserver(resizePlot).observe(canvas);
el("zoom-in").onclick = () => setZoom(viewport.zoom * 1.25);
el("zoom-out").onclick = () => setZoom(viewport.zoom / 1.25);
el("zoom-reset").onclick = () => setZoom(1);
canvas.addEventListener("wheel", event => {
  if (!config || event.deltaY === 0 || event.ctrlKey || event.metaKey) return;
  const [u, v] = plotPosition(event, canvas.getBoundingClientRect());
  event.preventDefault();
  setZoom(viewport.zoom * (event.deltaY < 0 ? 1.25 : 0.8), u, v);
}, {passive: false});
canvas.onpointerdown=e=>{
  if (!plane) return;
  if (e.button === 1) {
    e.preventDefault();
    if (viewport.zoom > 1) {
      canvas.setPointerCapture(e.pointerId);
      pan = {pointerId: e.pointerId, x: e.clientX, y: e.clientY};
      canvas.classList.add("panning");
    }
    return;
  }
  if (e.button !== 0 || pan) return;
  const r = canvas.getBoundingClientRect();
  const [u, v] = plotPosition(e, r);
  if(u<0||u>1||v<0||v>1)return;
  const {left, top, zoom} = viewport;
  const x = (2 * (left + u / zoom) - 1) * plane.xLimit;
  const y = (1 - 2 * (top + v / zoom)) * plane.yLimit;
  if(mode==="add"){
    if(data.points.length>=500){status("The editor supports 500 points.",true);return;}
    data.points.push([x,y,Number(el("active").value)]);
  }else{
    let nearest = -1, radius = 12;
    data.points.forEach(([a, b], i) => {
      const distance = Math.hypot((x - a) * r.width * zoom / (2 * plane.xLimit),
        (y - b) * r.height * zoom / (2 * plane.yLimit));
      if (distance <= radius) {
        radius = distance;
        nearest = i;
      }
    });
    if(nearest<0)return;
    data.points.splice(nearest,1);
  }
  invalidate();
};
canvas.addEventListener("pointermove", event => {
  if (pan?.pointerId !== event.pointerId) return;
  if (!(event.buttons & 4)) {
    canvas.releasePointerCapture(event.pointerId);
    return;
  }
  const {width, height} = canvas.getBoundingClientRect();
  moveViewport(
    viewport.left - (event.clientX - pan.x) / (width * viewport.zoom),
    viewport.top - (event.clientY - pan.y) / (height * viewport.zoom),
  );
  pan.x = event.clientX;
  pan.y = event.clientY;
  draw();
});
canvas.addEventListener("lostpointercapture", event => {
  if (pan?.pointerId !== event.pointerId) return;
  pan = null;
  canvas.classList.remove("panning");
});
canvas.addEventListener("auxclick", event => {
  if (event.button === 1) event.preventDefault();
});
function drawRegion(result) {
  const bytes = atob(result.labels);
  raster = document.createElement("canvas");
  rasterBounds = {xLimit: result.xLimit ?? config.xLimit, yLimit: result.yLimit ?? config.yLimit};
  raster.width = result.width;
  raster.height = result.height;
  const painter = raster.getContext("2d", {willReadFrequently: true});
  const image = painter.createImageData(result.width, result.height);
  const palette = new Map();
  for (let i = 0; i < result.width * result.height; i++) {
    const value = bytes.charCodeAt(2 * i) | (bytes.charCodeAt(2 * i + 1) << 8);
    if (!palette.has(value)) {
      painter.fillStyle = value === 0 ? noveltyColor
        : value === config.unassigned ? unassignedColor : regionColor(value);
      painter.clearRect(0, 0, 1, 1);
      painter.fillRect(0, 0, 1, 1);
      palette.set(value, painter.getImageData(0, 0, 1, 1).data);
    }
    image.data.set(palette.get(value), 4 * i);
  }
  painter.putImageData(image, 0, 0);
}

function logEntry(message, elapsed) {
  const log = el("training-log");
  const entry = document.createElement("div"), time = document.createElement("time");
  entry.className = "log-entry";
  time.textContent = elapsed.toFixed(2) + "s";
  entry.append(time, message);
  log.append(entry);
  log.scrollTop = log.scrollHeight;
}

async function readTraining(response, current) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let result;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (current !== version) continue;
        if (event.log) logEntry(event.log, event.elapsed);
        if (event.error) throw Error(event.error);
        if (event.result) result = event.result;
      }
    }
    if (current === version && !result) throw Error("Training ended without a decision region.");
    return result;
  } finally {
    reader.releaseLock();
  }
}

async function request(train, gridOnly = false) {
  if (pending || !plane || (!train && !token)) return;
  const current=version, params={};
  const method = el("method").value, cut = el("cut"), gridControl = el("grid-height");
  const threshold = gridOnly ? appliedThreshold : cut.valueAsNumber;
  const gridHeight = Number(gridControl.value);
  if(train){
    for(const input of el("params").querySelectorAll("[data-key]")){
      if(input.parentElement.hidden)continue;
      if(!input.value || !input.checkValidity()){input.reportValidity();status("Check the training parameters.",true);return;}
      params[input.dataset.key]=input.tagName==="SELECT"?input.value:Number(input.value);
    }
    const preset = config.presets[el("dataset").value]?.[method];
    if (preset?.threshold !== undefined) {
      params.threshold = radiusMethods.has(method)
        ? Math.max(0.01, Math.round(preset.threshold * 100) / 100)
        : preset.threshold;
    }
  } else if (!gridOnly && (!cut.value || !Number.isFinite(threshold) ||
      (radiusMethods.has(method) && !cut.checkValidity()))) {
    status(radiusMethods.has(method)
      ? "Enter a class radius multiplier of at least 0.01 in increments of 0.01."
      : "Enter a numeric threshold.", true);
    return;
  }
  clearTimeout(resizeTimer);
  resizePending = false;
  pending=true;controls();status(train?"Fitting model…":"Updating region…");
  let timer;
  const started = performance.now();
  const elapsed = () => (performance.now() - started) / 1000;
  if (train) {
    el("train-label").textContent = "Fitting…";
    el("training-log").replaceChildren();
    logEntry("Sending training data", 0);
    el("elapsed").textContent = "0.0 s";
    timer = setInterval(() => { el("elapsed").textContent = elapsed().toFixed(1) + " s"; }, 100);
  }
  try{
    const body = train
      ? {dataset: el("dataset").value, method, points: data.points, classes: data.classes,
         parameters: params}
      : {token, threshold};
    if (config.adaptiveGrid) body.grid = testingGrid();
    else if (config.gridHeights.length) body.gridHeight = gridHeight;
    const response=await fetch(train?"/train":"/region",{method:"POST",
      headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const streaming = train && response.ok;
    const result = streaming ? await readTraining(response, current) : await response.json();
    if(current!==version)return;
    if(!response.ok)throw Error(result.error);
    if (train) {
      token = result.token;
      cut.value = result.threshold;
    }
    if (!gridOnly) {
      appliedThreshold = cut.valueAsNumber;
      cut.defaultValue = cut.value;
    }
    drawRegion(result);
    draw();
    status(train ? "Model trained" : "Decision regions updated");
  } catch (err) {
    if (current === version) {
      if (gridOnly && raster) gridControl.value = raster.height;
      status(err.message, true);
    }
  } finally {
    if (train) {
      clearInterval(timer);
      el("train-label").textContent = "Fit model";
      el("elapsed").textContent = elapsed().toFixed(1) + " s";
    }
    pending = false;
    controls();
    scheduleGridResize();
  }
}
for(const tool of ["add","remove"])el(tool).onclick=()=>{
  mode=tool;
  for(const id of ["add","remove"])el(id).setAttribute("aria-pressed",id===mode);
};
el("classes").onchange=()=>{
  const count=Number(el("classes").value);
  if(!Number.isInteger(count)||count<1||count>500||data.points.some(p=>p[2]>count)){
    el("classes").value=data.classes;status("Choose 1–500 classes. Remove points in higher classes before reducing the count.",true);return;
  }
  data.classes=count;classList();invalidate();
};
el("train").onclick=()=>request(true);el("apply").onclick=()=>request(false);
el("cut").oninput = event => {
  const cut = event.currentTarget;
  if (!radiusMethods.has(el("method").value) && Number.isFinite(cut.valueAsNumber)) {
    cut.defaultValue = cut.value;
  }
};
el("grid-height").onchange = () => { if (token) request(false, true); };
el("method").onchange=parameters;el("dataset").onchange=selectDataset;
fetch("/config").then(r=>r.json()).then(result=>{
  config = {...result, gridHeights: Array.isArray(result.gridHeights) ? result.gridHeights : []};
  for (const [id, name] of Object.entries(methods)) el("method").add(new Option(name, id));
  const gridControl = el("grid-height");
  if (config.gridHeights.length) {
    for (const height of config.gridHeights) {
      gridControl.add(new Option(`${height * 3 / 2} × ${height}`, height));
    }
    gridControl.value = config.defaultGridHeight;
  } else {
    gridControl.add(new Option("Server default"));
    const note = el("grid-note");
    note.hidden = false;
    note.textContent = "Restart novelty-browser and reload this page to enable grid resolution controls.";
  }
  selectDataset();
  setZoom(1);
}).catch(err=>status(err.message,true));
