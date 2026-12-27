import {openK3Trace} from '/k3_perfetto.js';
import {inspectSource, resetSource} from '/k3_source.js';
import {validateGrid, showGrid, showCounters, indexOperations, showOperations} from '/k3_blocks.js';

const byId = id => document.getElementById(id);
const sha = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const ordinal = n => String(n+1).padStart(3,'0');
const ms = ns => ns > 0 && ns < 1000 ? '<0.001' : (ns / 1e6).toFixed(3);
const text = value => typeof value === 'string' && value.trim().length > 0;
const stages = [...document.querySelectorAll('[data-kind]')];
const irStages = ['ttir','ttsharedir','llir'];
const MiB = 1024 * 1024;
const traceFile = 'trace.pftrace';
const params = new URLSearchParams(location.search);
const runId = params.get('run');
const programEndpoint = runId !== null
  ? '/api/recordings/'+(/^[a-f0-9]{32}$/.test(runId) ? runId : 'invalid')
  : '/api/program';
const traceEndpoint = programEndpoint+'/trace.pftrace';
let active, selected = 0, stage = 'ttir', loading = false;

function el(tag, label, style) {
  const node = document.createElement(tag);
  node.textContent = label;
  if (style) node.className = style;
  return node;
}

// A board's monotonic clock exceeds Number.MAX_SAFE_INTEGER after 104 days.
// Subtract the recording origin before converting nanoseconds to chart values.
function parseRecording(source) {
  const run = JSON.parse(source, (key, value, context) => {
    if ((key !== 'start_ns' && key !== 'end_ns') || !Number.isInteger(value)) return value;
    if (context?.source && /^\d+$/.test(context.source)) return BigInt(context.source);
    if (!Number.isSafeInteger(value)) throw Error('This browser cannot read the full timestamp precision.');
    return BigInt(value);
  });
  const origin = run?.events?.[0]?.start_ns;
  if (Array.isArray(run?.events) && typeof origin === 'bigint' && origin >= 0n) {
    for (const event of run.events) {
      for (const key of ['start_ns','end_ns']) {
        for (const interval of [event,event?.launcher_build,event?.execution]) {
          if (typeof interval?.[key] === 'bigint') interval[key] = Number(interval[key] - origin);
        }
      }
    }
  }
  validate(run);
  return run;
}

// Distinct Triton compilations can produce byte-identical objects. Only IR
// follows a compilation; disassembly always follows the corresponding binary.
function artifactKey(event, ext, executed = false) {
  if (irStages.includes(ext)) return event.compile_id ?? event.compiled_object_sha256;
  return executed ? event.executed_sha256 : event.compiled_object_sha256;
}

function validate(run) {
  if (run?.schema !== 'ruyi.cpu.launch.v1' || run.mode !== 'diagnostic')
    throw Error('Expected a CPU launch diagnostic (ruyi.cpu.launch.v1).');
  const {files, events, environment: env} = run;
  if (!sha(run.script_sha256) || !sha(env?.driver_sha256) || ![env.machine,env.triton,env.torch].every(text))
    throw Error('Missing script or environment information in run.json.');
  if (!sha(files?.[traceFile])) throw Error('Missing trace.pftrace digest in run.json.');
  if (!Array.isArray(events) || !events.length || events.length > 10000) throw Error('Expected 1 to 10,000 CPU launch events in run.json.');
  validateGrid(events,env);
  const compilations = new Map(), binaries = new Map(), irKeys = new Set();
  let previous = 0;
  for (const [i, event] of events.entries()) {
    const {compiled_object_sha256:c, executed_sha256:x, selected:path, start_ns:start, end_ns:end, grid, threads, reason} = event || {};
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < previous || end <= start ||
        !Number.isInteger(threads) || threads < 0 || threads > 65535 || !Array.isArray(grid) || grid.length !== 3 ||
        !grid.every(n => Number.isInteger(n) && n > 0 && n < 2**31) || !text(reason) ||
        !/^[a-z][a-z0-9_]{0,63}$/.test(reason) || (path === 'panel32') !== (reason === 'eligible'))
      throw Error('Invalid launch metadata at '+ordinal(i)+'.');
    const build = event.launcher_build;
    if (build != null && (path !== 'original' || Object.keys(build).length !== 2 ||
        !Number.isSafeInteger(build.start_ns) || !Number.isSafeInteger(build.end_ns) ||
        !(start < build.start_ns && build.start_ns < build.end_ns && build.end_ns < end)))
      throw Error('Invalid launcher build interval at '+ordinal(i)+'.');
    if ('execution' in event) {
      const w = event.execution;
      if (!w || Object.keys(w).length !== 2 || !Number.isSafeInteger(w.start_ns) || !Number.isSafeInteger(w.end_ns)
          || !(start < w.start_ns && w.start_ns < w.end_ns && w.end_ns < end) || (build && build.end_ns > w.start_ns))
        throw Error('同步执行区间无效 · '+ordinal(i));
    }
    if ('kernel_source_sha256' in event && (!sha(event.kernel_source_sha256) || !event.kernel))
      throw Error('内核文件摘要无效 · '+ordinal(i));
    previous = end;
    if (!['original','panel32'].includes(path) || !sha(c) || !sha(x) || (path === 'original') !== (c === x) ||
        files['artifacts/'+c+'.obj'] !== c || (path === 'panel32' && files['artifacts/'+x+'.so'] !== x))
      throw Error('Missing or inconsistent binary identity at launch '+ordinal(i)+'.');
    if (binaries.get(c) === 'so' || (path === 'panel32' && binaries.get(x) === 'obj'))
      throw Error('Conflicting binary types at launch '+ordinal(i)+'.');
    binaries.set(c,'obj');
    if (path === 'panel32') binaries.set(x,'so');
    const {compile_id:id, kernel} = event;
    if (event.shape_mnk !== undefined && (kernel !== 'matmul_kernel_aligned' ||
        !launchShape(event) || event.shape_mnk.some(n => n >= 2**31)))
      throw Error('Invalid matrix dimensions at launch '+ordinal(i)+'.');
    if (event.dtype !== undefined && (!event.shape_mnk || !['float16','float32','bfloat16'].includes(event.dtype)))
      throw Error('Invalid data type at launch '+ordinal(i)+'.');
    if (kernel !== undefined && (typeof kernel !== 'string' || !/^[A-Za-z_][A-Za-z0-9_]{0,159}$/.test(kernel)))
      throw Error('Invalid Triton kernel name at launch '+ordinal(i)+'.');
    if (id !== undefined) {
      if (!sha(id)) throw Error('Invalid compile ID at launch '+ordinal(i)+'.');
      const prior = compilations.get(id);
      if (prior && (prior.compiled_object_sha256 !== c || prior.kernel !== kernel ||
          prior.kernel_source_sha256 !== event.kernel_source_sha256))
        throw Error('Conflicting compilation identity at launch '+ordinal(i)+'.');
      if (!irStages.some(ext => files['artifacts/'+id+'.'+ext]))
        throw Error('Missing compiler IR for launch '+ordinal(i)+'.');
      compilations.set(id,event);
    }
    irKeys.add(artifactKey(event,'ttir'));
  }
  for (const id of compilations.keys()) {
    if (binaries.has(id)) throw Error('Compile ID conflicts with a binary identity.');
  }
  for (const [name, digest] of Object.entries(files)) {
    if (name === traceFile) continue;
    const match = /^artifacts\/([0-9a-f]{64})\.(obj|so|ttir|ttsharedir|llir|isa)$/.exec(name);
    if (!sha(digest) || !match) throw Error('Unexpected file or digest in run.json: '+name);
    const [, key, ext] = match;
    if (irStages.includes(ext) ? !irKeys.has(key) : !binaries.has(key) || (ext !== 'isa' && binaries.get(key) !== ext))
      throw Error('File does not match any recorded launch: '+name);
    if ((ext === 'obj' || ext === 'so') && key !== digest)
      throw Error('Binary name and SHA-256 disagree: '+name);
  }
}

async function verify(file, name, digest) {
  if (!file || !file.size) throw Error('Missing or empty file: '+name);
  if (file.size > 16*MiB) throw Error('File exceeds the 16 MiB review limit: '+name);
  const hash = await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
  const actual = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2,'0')).join('');
  if (actual !== digest) throw Error('SHA-256 mismatch: '+name);
}

// A folder selection stays in memory. Never fall back to a server file for a
// missing artifact, even if the same digest exists in the recorder's session.
async function folderRecording(list) {
  const files = new Map();
  for (const file of list) {
    const path = file.webkitRelativePath.split('/').slice(1).join('/');
    if (files.has(path)) throw Error('Duplicate recording file: '+path);
    files.set(path,file);
  }
  const manifest = files.get('run.json');
  if (!manifest) throw Error('所选目录缺少 run.json，请选择原始诊断目录。');
  if (manifest.size > 8*MiB) throw Error('run.json exceeds the 8 MiB review limit.');
  const run = parseRecording(await manifest.text());
  for (const path of files.keys()) {
    if (path.startsWith('artifacts/') && !run.files[path]) throw Error('Unlisted recording artifact: '+path);
  }
  const entries = Object.entries(run.files);
  if (entries.length > 512 || entries.reduce((size,[path]) => size + (files.get(path)?.size || 0),0) > 128*MiB)
    throw Error('Recording exceeds 512 files or 128 MiB.');
  for (const [i, [name, digest]] of entries.entries()) {
    byId('progress').textContent = '核验文件 '+(i+1)+' / '+entries.length+'…';
    await verify(files.get(name),name,digest);
  }
  return {run, files, name:list[0].webkitRelativePath.split('/')[0]};
}

async function pairedAttention(run) {
  const response = await fetch(programEndpoint+'/attention',{cache:'no-store'});
  if (response.status === 404 || response.status === 204) return null;
  if (!response.ok) throw Error('Could not read the attention trial.');
  const trial = await response.json();
  if (!trial?.cases?.length) return null;
  if (trial.sources_sha256?.['attention_trial.py'] !== run.script_sha256 || trial.environment?.auto !== '0')
    throw Error('Attention trial does not match this recording.');
  let end = 0;
  for (const c of trial.cases) {
    const values = [c.median_us?.upstream,c.median_us?.direct,c.median_us?.candidate,
      c.direct_vs_upstream?.time_change_pct,c.candidate_vs_upstream?.speedup,c.candidate_vs_direct?.time_change_pct];
    if (!values.every(Number.isFinite) || !Array.isArray(c.shape) || c.shape.length !== 4 || typeof c.causal !== 'boolean')
      throw Error('Invalid attention measurement.');
    const range = c.launch_range;
    if (range === null) continue;
    if (!Array.isArray(range) || range.length !== 2 || !range.every(Number.isInteger) ||
        range[0] !== end+1 || range[1] < range[0] || range[1] > run.events.length)
      throw Error('Invalid attention launch range.');
    end = range[1];
  }
  if (end !== run.events.length) throw Error('Incomplete attention launch ranges.');
  return trial;
}

async function serverRecording() {
  // Retired links must never fall through to a different recording.
  if (params.has('example') || ['folder','phases'].includes(params.get('open'))) return null;
  const response = await fetch(programEndpoint,{cache:'no-store'});
  if (response.status === 404 && runId === null) return null;
  if (!response.ok) throw Error('该录制不可用，请检查文件是否完整。');
  const run = parseRecording(await response.text());
  const data = await fetch(programEndpoint+'/measurement', {cache:'no-store'});
  if (!data.ok && data.status !== 404) throw Error('Unable to read the matching process measurement.');
  const measured = data.ok ? await data.json() : null;
  let notice = '', job = null;
  if (runId) {
    const state = await fetch('/api/k3-jobs',{cache:'no-store'});
    if (state.ok) {
      job = (await state.json()).jobs.find(item => item.id === runId && item.ready);
      if (job?.status === 'partial') notice = job.message;
    }
  }
  let attention = null;
  if (runId === null) {
    try { attention = await pairedAttention(run); }
    catch { notice = 'The attention comparison could not be verified. Diagnostic launches are still available.'; }
  }
  let routes = null;
  if (runId === null && !measured && !attention) {
    const paired = await fetch(programEndpoint+'/routes',{cache:'no-store'});
    if (!paired.ok && paired.status !== 404) throw Error('Unable to read the paired trial.');
    if (paired.ok) routes = await paired.json();
    if (routes && routes.trace_sha256 !== run.files[traceFile])
      throw Error('Route comparison does not match this trace.');
  }
  const result = await fetch(programEndpoint+'/diagnosis',{cache:'no-store'});
  if (!result.ok) throw Error('诊断不可用，请重新打开录制。');
  const diagnosis = await result.json();
  if (diagnosis.trace_sha256 !== run.files[traceFile] || diagnosis.launch_count !== run.events.length)
    throw Error('录制已变化，请重新打开。');
  const name = runId ? '本地录制 '+runId.slice(0,8) : '已保存的录制';
  return {run, name, measured, notice, attention, routes, diagnosis, job};
}

function releaseView(view) {
  delete view.gridJump;
  if (view.dataset.url) URL.revokeObjectURL(view.dataset.url);
  delete view.dataset.url;
  view.replaceChildren();
}

async function readArtifact(recording,name) {
  if (recording.files) return recording.files.get(name);
  const response = await fetch(programEndpoint+'/'+name,{cache:'no-store'});
  if (!response.ok) throw Error('该文件不可用或录制已变化。');
  const file = await response.blob();
  await verify(file,name,recording.run.files[name]);
  return file;
}

async function showArtifact(side, targetLine) {
  const view = byId(side+'-view');
  const executed = side === 'executed';
  const event = active.run.events[selected];
  const ext = executed ? 'isa' : stage;
  const key = artifactKey(event,ext,executed);
  const name = 'artifacts/'+key+'.'+ext;
  releaseView(view);
  if (!active.run.files[name]) {
    view.append(el('p','未记录 .'+ext+' 文件'));
    if (executed) showOperations(event, null, '未记录执行文件的反汇编。');
    return;
  }
  const status = el('p','正在读取 .'+ext+'…');
  view.append(status);
  try {
    const file = await readArtifact(active,name);
    const source = await file.text();
    if (!status.isConnected) return;
    const binary = ext === 'isa' && source.match(/^([0-9a-f]{64})\.(obj|so):\s+file format/m);
    if (binary && binary[1] !== key) throw Error('The disassembly names a different binary.');
    const block = byId('artifact').content.cloneNode(true);
    const pre = block.querySelector('pre');
    pre.setAttribute('aria-label',side+' '+ext);
    block.querySelector('code').textContent = source;
    const lines = source.trimEnd().split('\n');
    block.querySelector('footer span').textContent = '.'+ext+' · '+lines.length.toLocaleString('en-US')+' lines';
    const link = block.querySelector('a');
    view.dataset.url = URL.createObjectURL(file);
    link.href = view.dataset.url;
    link.download = key+'.'+ext;
    view.replaceChildren(block);
    if (ext === 'llir' && targetLine && lines[targetLine-1]) {
      const pos = lines.slice(0,targetLine-1).reduce((n,s)=>n+s.length+1,0);
      const line = lines[targetLine-1];
      const mark = el('mark',line);
      pre.querySelector('code').replaceChildren(source.slice(0,pos),mark,source.slice(pos+line.length));
      pre.scrollTop = Math.max(0,targetLine-4)*parseFloat(getComputedStyle(pre).lineHeight);
      view.closest('article').scrollIntoView({block:'center'});
      return;
    }
    if (ext === 'isa') {
      const ops = indexOperations(lines,executed && event.selected === 'panel32' ? 'our_a100_16x32' : event.kernel);
      const jump = (match,focus=true) => {
        view.gridJump = () => jump(match,false);
        if (focus) detail.open = true;
        const line = lines[match.index];
        const start = lines.slice(0,match.index).reduce((n,s)=>n+s.length+1,0);
        const mark = el('mark',line);
        pre.querySelector('code').replaceChildren(source.slice(0,start),mark,source.slice(start+line.length));
        pre.scrollLeft = 0;
        pre.scrollTop = Math.max(0,match.index-3)*parseFloat(getComputedStyle(pre).lineHeight);
        if (focus) {
          pre.focus({preventScroll:true});
          view.closest('article').scrollIntoView({block:'center'});
        }
      };
      if (executed) {
        showOperations(event,ops,'',jump);
      }
      const target = ops.compute || ops.reduce || ops.load || ops.store;
      if (target) {
        const btn = el('button','定位 '+target.mnemonic);
        btn.type = 'button';
        btn.onclick = () => jump(target);
        view.querySelector('footer a').before(btn);
        jump(target,false);
        return;
      }
      delete view.gridJump;
    }
    // Start at the first function or entry point, leaving the full listing scrollable.
    const line = ext === 'isa' && event.selected === 'panel32' && executed
      ? lines.findIndex(s => s.endsWith(' <our_mm_out>:'))
      : lines.findIndex(s => /^module\s|^define\s|^[0-9a-f]+ <.+>:$/.test(s));
    if (line > 0) pre.scrollTop = line * parseFloat(getComputedStyle(pre).lineHeight);
  } catch (err) {
    if (!status.isConnected) return;
    if (executed) showOperations(event,null,'反汇编未通过核验，请在下方重试。');
    const retry = el('button','重试');
    retry.onclick = () => showArtifact(side);
    status.replaceChildren(err.message+' ',retry);
  }
}

function selectStage(kind, line) {
  stage = kind;
  for (const button of stages) button.setAttribute('aria-pressed',button.dataset.kind === kind);
  if (detail.open) showArtifact('compiled', line);
}
for (const button of stages) button.onclick = () => selectStage(button.dataset.kind);

const inputs = byId('launch-inputs');
const detail = byId('code-detail');
detail.addEventListener('toggle', () => {
  if (detail.open && active && !byId('compiled-view').childElementCount) {
    showArtifact('compiled');
    byId('executed-view').gridJump?.();
  }
});

function launchShape({shape_mnk:shape}) {
  return Array.isArray(shape) && shape.length === 3 && shape.every(n => Number.isSafeInteger(n) && n > 0)
    ? shape : null;
}

function showInputs(event) {
  const {dtype, kernel} = event, shape = launchShape(event);
  const args = [];
  if (shape) args.push('M '+shape[0]+' × N '+shape[1]+' × K '+shape[2]);
  if (text(dtype)) args.push(dtype.toUpperCase());
  inputs.replaceChildren();
  if (args.length) inputs.append('输入  ',el('strong',args.join(' · ')));
  if (text(kernel) && byId('program-name').textContent !== kernel) inputs.append(args.length ? '   ·   内核  ' : '内核  ',el('code',kernel));
  inputs.hidden = !inputs.hasChildNodes();
}

async function exportOperator(all, fromTop=false) {
  if (!active || loading || active.files) return;
  const view = active, index = selected;
  const status = byId(fromTop?'export-message':'report-status');
  status.hidden = false;
  const key = all ? 'all' : String(index+1);
  const label = all ? 'all' : ordinal(index);
  byId('export-review').disabled = byId('report-one').disabled = true;
  status.textContent = '正在核对录制并生成报告…';
  try {
    const reply = await fetch(programEndpoint+'/operator-report/'+key+'.zip',{cache:'no-store'});
    if (!reply.ok || reply.headers.get('content-type') !== 'application/zip')
      throw Error('录制校验失败，请重新打开录制。');
    const file = await reply.blob();
    if (view !== active || (!all && index !== selected)) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(file);
    link.download = 'operator-'+label+'-'+view.run.files[traceFile].slice(0,8)+'.zip';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    status.textContent = '报告已导出';
  } catch (err) {
    if (view === active) status.textContent = err.message;
  } finally {
    byId('export-review').disabled = byId('report-one').disabled = false;
  }
}
byId('export-review').onclick = () => exportOperator(true,true);
byId('report-one').onclick = () => exportOperator(false);

async function showLoopPlan(recording,index,e) {
  const box=byId('loop-plan'), status=byId('loop-status'), lines=byId('loop-lines');
  box.hidden = e.kernel !== 'matmul_kernel_aligned' || e.selected !== 'original';
  if (box.hidden) return;
  lines.replaceChildren();
  byId('loop-how').open=false;
  byId('loop-how').hidden=true;
  byId('loop-command').textContent='';
  if (recording.files) {
    status.textContent='未采集。可用 loops plan 离线核对循环边界。';
    return;
  }
  status.textContent='正在核对编译产物…';
  try {
    const response=await fetch(programEndpoint+'/loop-plan/'+(index+1),{cache:'no-store'});
    if (!response.ok) throw Error();
    const plan=await response.json(), row=plan.launches[0];
    if (active!==recording || selected!==index) return;
    if (plan.trace_sha256!==recording.run.files[traceFile] || row.launch!==index+1 ||
        row.compiled_object_sha256!==e.compiled_object_sha256 || row.measured!==false) throw Error();
    if (!row.eligible) { status.textContent='未采集。'+row.detail; return; }
    if (!sha(row.expect) || row.llir_sha256!==recording.run.files['artifacts/'+artifactKey(e,'llir')+'.llir']) throw Error();
    status.textContent='未采集阶段耗时 · 点击定位 LLVM IR';
    if (!row.sites.prepare) status.textContent+=' · 单步 K，独立准备和跨步合并不适用';
    for (const [key,name] of Object.entries({copy_a:'A 读取与转换',copy_b:'B 读取与转换',
        prepare:'累加器准备',dot:'乘加循环',carry:'结果合并',writeback:'写回'})) {
      if (!row.sites[key]) continue;
      const button=el('button',name+' · '+row.sites[key]);
      button.type='button';
      button.onclick=()=>{detail.open=true; selectStage('llir',row.sites[key]);};
      lines.append(button);
    }
    byId('loop-rounds').textContent='脚本运行一次，使用本次输入另做 '+row.warmups+' 对预热和 '+row.rounds+' 对复测。';
    byId('loop-command').textContent='bash ~/ruyi-profiler-triton39-11b5b8d/ruyi-cpu.sh loops --launch '+
      row.launch+' --threads '+row.threads+' --expect '+row.expect+' --warmups '+row.warmups+
      ' --rounds '+row.rounds+' --output loops-'+ordinal(index)+'.json';
    byId('loop-how').hidden=false;
  } catch {
    if (active===recording && selected===index) status.textContent='无法核对循环位置，请重新打开录制。';
  }
}

function selectLaunch(index) {
  const rows = byId('rows').children;
  rows[selected]?.setAttribute('aria-pressed','false');
  selected = index;
  rows[index].setAttribute('aria-pressed','true');
  const e = active.run.events[index], special = e.selected === 'panel32';
  byId('report-one').textContent = '导出调用 '+ordinal(index);
  byId('report-status').textContent = '';
  byId('report-one').closest('.operator-export').hidden = !!active.files;
  byId('folder-export').hidden = !active.files;
  byId('folder-command').textContent = 'python -m ruyiai_profiler operator-report "PATH_TO_RECORDING" --launch '+(index+1)+' --output operator-'+ordinal(index)+'.zip';
  showInputs(e);
  const compiled = e.compiled_object_sha256, executed = e.executed_sha256;
  byId('launch-title').textContent = '调用 '+ordinal(index)+' · Triton-RISCV → '+implementation(e);
  byId('configuration').textContent = '起点 '+ms(e.start_ns-active.run.events[0].start_ns)+' ms  ·  网格 '+e.grid.join(' × ')+'  ·  线程设置 '+(e.threads || '运行时默认');
  byId('configuration').title = (e.end_ns-e.start_ns).toLocaleString('en-US')+' ns';
  showLaunchCost(e);
  showGrid(e);
  showLoopPlan(active,index,e);
  const note = byId('selection-note');
  note.hidden = false;
  note.textContent = special ? 'Triton-RISCV 启动时调用已编译的 panel32 库。原内核的编译产物仅供对照。' :
    active.diagnosis?.selection?.[index+1]?.detail || decision(e,index);
  note.title = e.reason;
  byId('executed-title').textContent = special ? '实际执行库' : '实际执行对象';
  byId('compiled-title').textContent = special ? '原内核 · 本次未执行' : '原内核编译产物';
  for (const [id,digest,suffix] of [['compiled-id',compiled,'obj'],['executed-id',executed,special?'so':'obj']]) {
    byId(id).textContent = digest.slice(0,16)+'.'+suffix;
    byId(id).title = 'SHA-256: '+digest;
  }
  byId('compilation').hidden = !e.compile_id;
  byId('compile-id').textContent = e.compile_id?.slice(0,12) || '';
  byId('compile-id').title = e.compile_id || '';
  const available = kind => !!active.run.files['artifacts/'+artifactKey(e,kind)+'.'+kind];
  for (const button of stages) {
    button.disabled = !available(button.dataset.kind);
    button.title = button.disabled ? '该调用未记录此项' : '';
  }
  selectStage(available(stage) ? stage : stages.find(b => !b.disabled)?.dataset.kind || 'ttir');
  const recording = active;
  inspectSource(recording,index,programEndpoint,async () => {
    if (!available('ttir')) return '';
    const name = 'artifacts/'+artifactKey(e,'ttir')+'.ttir';
    return (await readArtifact(recording,name)).text();
  });
  if (!detail.open) releaseView(byId('compiled-view'));
  showOperations(e,null,'正在核验反汇编…');
  showArtifact('executed');
}

function setupLaunchFilter(entries) {
  const field = byId('launch-filter'), list = byId('rows');
  let range = null, current = null;
  byId('case-filter').hidden = true;
  byId('case-label').textContent = '';
  field.value = '';
  let path = 'all';
  const switcher = byId('path-switch');
  switcher.replaceChildren();
  const n = entries.filter(row => row.specialized).length;
  const filters = [['all','全部',entries.length]];
  if (n && n < entries.length) filters.push(['original','原内核',entries.length-n],['panel32','panel32 库',n]);
  switcher.hidden = filters.length === 1;
  for (const [key,label,count] of filters) {
    const button = el('button',label+' '+count);
    button.dataset.path = key;
    button.type = 'button';
    button.onclick = () => {path = key; field.oninput();};
    switcher.append(button);
  }
  field.oninput = () => {
    for (const button of switcher.children)
      button.setAttribute('aria-pressed',button.dataset.path === path ? 'true' : 'false');
    const query = field.value.trim().toLowerCase().replace(/\s*[×x]\s*/g,'x');
    let first = -1, matches = 0;
    // Keep event IDs, the duration scale and binary links stable when filtering.
    entries.forEach(({button, search, specialized}, i) => {
      const matchPath = path === 'all' || specialized === (path === 'panel32');
      const match = matchPath && (!range || (i+1 >= range[0] && i+1 <= range[1])) && search.includes(query);
      button.hidden = !match;
      if (!match) return;
      if (first < 0) first = i;
      matches++;
    });
    byId('case-filter').hidden = !range;
    byId('counts').textContent = query || range || path !== 'all'
      ? '显示 '+matches+' / '+entries.length : switcher.hidden ? '共 '+entries.length+' 次' : '';
    byId('no-launches').hidden = matches > 0;
    byId('inspector').hidden = matches === 0;
    if (matches === 0) return;
    if (entries[selected].button.hidden) {
      selectLaunch(first);
      if (!active.files && !active.attention && location.hash.startsWith('#launch-'))
        history.replaceState(null,'','#launch-'+(first+1));
    }
    const row = entries[selected].button;
    if (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = row.offsetTop;
  };
  field.oninput();
  function setCase(next, button, label, filter = 'all') {
    current?.setAttribute('aria-pressed','false');
    current = button;
    current?.setAttribute('aria-pressed','true');
    range = next;
    byId('case-filter').hidden = !range;
    byId('case-label').textContent = label;
    path = filter;
    if (!range) field.value = '';
    field.oninput();
    byId('list-title').focus({preventScroll:true});
    byId('launch-list').scrollIntoView({block:'start'});
  }
  byId('clear-case').onclick = () => setCase(null,null,'');
  return setCase;
}

function showAttention(trial, setCase) {
  const rows = byId('warm-rows');
  rows.replaceChildren();
  byId('attention').hidden = !trial;
  byId('warm-scope').textContent = byId('warm-coverage').textContent = '';
  if (!trial) return;
  const {cases, rounds_per_case: rounds} = trial;
  const paired = cases.filter(c => c.launch_range).length;
  const faster = cases.filter(c => c.median_us.candidate < c.median_us.direct).length;
  const slower = cases.filter(c => c.median_us.candidate > c.median_us.direct).length;
  byId('warm-scope').textContent = '与直接写回相比，候选实现 '+faster+' 组中位耗时更低，'+slower+' 组更高。每组预热后独立计时 '+rounds+' 轮，含输出分配，不含校验。';
  byId('warm-coverage').textContent = cases.length+' 组中有 '+paired+' 组另录了诊断，顺序为原版、直接写回、候选。';
  const headings = Array.from(byId('warm-table').tHead.rows[0].cells, cell => cell.textContent);
  const delta = value => (value > 0 ? '+' : '')+value.toFixed(2)+'%';
  for (const c of cases) {
    const row = el('tr',''), times = c.median_us;
    const shape = c.shape.join('×'), mask = c.causal ? '因果' : '无';
    const label = shape+' · '+(c.causal ? 'Causal mask' : 'No mask');
    const input = el('th',shape);
    input.scope = 'row';
    const direct = el('td',times.direct.toFixed(1));
    direct.append(el('span',delta(c.direct_vs_upstream.time_change_pct),'change'));
    const candidate = el('td',times.candidate.toFixed(1));
    candidate.append(el('span',c.candidate_vs_upstream.speedup.toFixed(2)+'×','change'));
    const path = c.expected_candidate_branch === 'short fused' ? '融合' :
      c.expected_candidate_branch === 'direct three-stage' ? '直接写回' : '未知';
    const diff = c.candidate_vs_direct.time_change_pct;
    const action = el('td','','case-action');
    if (c.launch_range) {
      const ids = c.launch_range.map(n => ordinal(n-1)).join('–');
      const button = el('button',ids);
      button.type = 'button';
      button.setAttribute('aria-pressed','false');
      button.setAttribute('aria-controls','rows');
      button.setAttribute('aria-label','Inspect launches '+ids+' for '+label);
      button.onclick = () => setCase(c.launch_range,button,label+' · Launches '+ids);
      action.append(button);
    } else action.textContent = '仅计时';
    row.append(input,el('td',mask),el('td',times.upstream.toFixed(1)),direct,candidate,el('td',path),
      el('td',delta(diff),diff < 0 ? 'less' : diff > 0 ? 'more' : ''),action);
    headings.forEach((heading,i) => { row.cells[i].dataset.label = heading; });
    rows.append(row);
  }
}

const duration = e => e.end_ns - e.start_ns;

function launchCost(e) {
  const total = duration(e);
  const native = e.execution ? duration(e.execution) : null;
  const build = !('launcher_build' in e) ? null : e.launcher_build ? duration(e.launcher_build) : 0;
  return {total,build,rest:build === null ? null : total-build,native};
}

function measurement(events) {
  if (events.every(e => e.execution)) return {key:'native',label:'同步执行',kind:'cost',
    scope:'从原生函数调用到返回，含接口与同步开销。'};
  if (events.every(e => 'launcher_build' in e)) return {key:'rest',label:'扣除构建后',kind:'remainder',
    scope:'仍含加载、调度和执行。'+(events.some(e=>e.execution) ? '仅部分调用单独记录了执行时间。' : '本次未单独记录执行时间。')};
  return {key:'total',label:'调用总计',kind:'unknown',scope:'构建时间记录不全，按完整调用显示。'};
}

function segments(e) {
  const {start_ns:start,end_ns:end,launcher_build:b,execution:w} = e;
  const parts = [];
  const other = b === undefined ? 'unknown' : w ? 'overhead' : 'remainder';
  if (b) parts.push([start,b.start_ns,other],[b.start_ns,b.end_ns,'build']);
  const after = b?.end_ns ?? start;
  if (w) parts.push([after,w.start_ns,other],[w.start_ns,w.end_ns,'cost'],[w.end_ns,end,other]);
  else parts.push([after,end,other]);
  return parts;
}

function paintLaunch(track,e,origin,span,i,interactive=false) {
  const labels = {cost:'同步执行',remainder:'扣除构建后',overhead:'其他调用开销',build:'启动库构建',unknown:'未拆分'};
  for (const [start,end,kind] of segments(e)) {
    if (end <= start) continue;
    const part = el(interactive ? 'button' : 'i','',kind);
    part.style.left = (start-origin)/span*100+'%';
    part.style.width = (end-start)/span*100+'%';
    part.title = ordinal(i)+' · '+labels[kind]+' · '+ms(end-start)+' ms';
    if (interactive) {
      part.type = 'button';
      part.setAttribute('aria-label',part.title+'，查看源码');
      part.onclick = () => active.inspect(i,true);
    }
    track.append(part);
  }
}

function metric(key,label,n,kind='',basis=null,seconds=false) {
  const item = el('div','',kind);
  const absent = n === null || (kind === 'build' && n === 0);
  const value = el('strong',absent ? (n === null ? '未记录' : '未观察到') : seconds ? (n/1e9).toFixed(3) : ms(n));
  if (!absent) value.append(el('small',seconds ? ' s' : ' ms'));
  if (!absent && basis) {
    const pct = 100*n/basis;
    const percent = pct > 0 && pct < 0.01 ? '<0.01' : pct < 100 && pct > 99.99 ? '>99.99' : pct.toFixed(2);
    value.append(el('small','  '+percent+'%'));
  }
  item.append(el('span',label),value);
  key.append(item);
}

function showLaunchCost(e) {
  const {total,build,rest,native} = launchCost(e);
  const key = byId('launch-key'), track = byId('launch-track');
  key.replaceChildren();
  track.replaceChildren();
  if (native !== null) metric(key,'同步执行',native,'cost');
  else if (rest !== null) metric(key,'扣除构建后',rest,'remainder');
  else metric(key,'调用总计',total,'unknown');
  if (native !== null && rest !== null) metric(key,'其他调用开销',rest-native,'overhead');
  metric(key,'启动库构建',build,build === null ? '' : 'build');
  if (rest !== null || native !== null) metric(key,'调用总计',total);
  paintLaunch(track,e,e.start_ns,total,selected);
  track.setAttribute('aria-label',Array.from(key.children,c=>c.textContent).join('，'));
  const scope = native !== null ? '同步执行含接口、调度和同步开销。' :
    build === null ? '本次没有单独记录构建和执行时间。' : '扣除启动库构建后仍含加载、调度和执行。';
  byId('phase-scope').textContent = scope + '未分别计时访存、打包、计算或等待。';
  const g = active.groups[selected];
  const same = g.calls.length;
  const repeat = byId('repeat-status');
  repeat.replaceChildren();
  if (same === 1) repeat.textContent = '该配置仅调用 1 次，无法判断预热后的耗时。';
  else if (!g.later.length) repeat.textContent = '同配置 '+same+' 次，未确认后续无构建调用。';
  else {
    const first = g.calls[0], nativeOnly = active.metric.key === 'native';
    const jump = (title,row) => {
      const button = el('button',title+' '+ordinal(row.i));
      button.type = 'button';
      button.onclick = () => active.inspect(row.i,true);
      return button;
    };
    repeat.append(jump('首次',first),' · '+(nativeOnly ? '同步执行 ' : '完整调用 ')+
      ms(nativeOnly ? first.native : first.total)+' ms　后续无构建 '+g.later.length+' 次 · 中位数 ',
      el('strong',ms(g.median)+' ms'),' ',jump('最接近',g.chosen),' · 输入内容未核对');
  }
}

function showJobTime(job,span) {
  const row = byId('job-time');
  row.replaceChildren();
  row.hidden = !Number.isFinite(job?.elapsed_s) || !['complete','partial'].includes(job.status);
  if (row.hidden) return;
  const seconds = t => t.toFixed(3)+' s';
  const stages = job.stage_durations_s && Object.keys(job.stage_durations_s).length ? job.stage_durations_s : null;
  const label = job.download_only ? '重试下载' : stages ? '任务总耗时' : '任务计时';
  row.append(el('strong',label+' '+seconds(job.elapsed_s)));
  if (job.download_only) return;
  if (stages) {
    for (const [key,title] of [['running','连接与诊断'],['fetching','下载与核验'],['measuring','独立计时任务']]) {
      if (Number.isFinite(stages[key])) row.append(el('span',title+' '+seconds(stages[key])));
    }
  } else if (job.pairs || job.measured) {
    row.append(el('span','未分段记录任务耗时'));
  } else if (job.elapsed_s >= span/1e9) {
    // Legacy attempts have no retry marker. Compare the readings without
    // inferring where the time went or aligning independent clocks.
    row.append(el('span','与调用首尾跨度相差约 '+(job.elapsed_s-span/1e9).toFixed(1)+' s，未分段记录'));
  }
}

function groupLaunches(events, rows, field) {
  const groups = new Map(), byLaunch = [];
  for (const row of rows) {
    const e = events[row.i];
    const key = e.kernel || e.compile_id ? JSON.stringify([
      e.kernel,e.compile_id,e.kernel_source_sha256,e.compiled_object_sha256,e.executed_sha256,
      e.selected,e.grid,e.threads,e.shape_mnk,e.dtype,e.reason,
      'worker_counters' in e, 'blocks' in e, e.block_status
    ]) : row.i;
    if (!groups.has(key)) groups.set(key,{sum:0, calls:[]});
    const g = groups.get(key);
    g.sum += row[field];
    g.calls.push(row);
    byLaunch.push(g);
  }
  const known = events.every(e => 'launcher_build' in e);
  for (const g of groups.values()) {
    g.later = known ? g.calls.slice(1).filter(r => events[r.i].launcher_build === null) : [];
    const times = g.later.map(r => r[field]).sort((a,b)=>a-b);
    const mid = Math.floor(times.length/2);
    g.median = times.length % 2 ? times[mid] : times.length ? (times[mid-1]+times[mid])/2 : null;
    g.chosen = g.later.length ? g.later.reduce((a,b) =>
      Math.abs(b[field]-g.median)<Math.abs(a[field]-g.median) ? b : a) :
      g.calls.reduce((a,b)=>b[field]>a[field] ? b : a);
  }
  active.groups = byLaunch;
  return [...groups.values()].reduce((a,b)=>b.sum>a.sum ? b : a);
}

function showCosts(events) {
  const span = events.at(-1).end_ns - events[0].start_ns;
  const known = events.every(e => 'launcher_build' in e);
  const rows = events.map((e,i) => ({i,...launchCost(e)}));
  const total = rows.reduce((n,r) => n+r.total,0);
  const builds = rows.reduce((n,r) => n+(r.build ?? 0),0);
  const unknown = rows.reduce((n,r) => n+(r.build === null ? r.total : 0),0);
  const gap = span-total;
  showJobTime(active.job,span);
  const key = byId('clock-key'), track = byId('clock-track');
  key.replaceChildren();
  track.replaceChildren();
  const seconds = span >= 1e9;
  const overview = (label,n,kind) => metric(key,label,n,kind,null,seconds && (n === 0 || n >= 1e6));
  overview('调用首尾跨度',span,'');
  const mixed = !known && unknown < total;
  overview(mixed ? '已记录的构建' : '启动库构建',unknown === total ? null : builds,unknown === total ? '' : 'build');
  const measured = rows.filter(r=>r.native !== null);
  const native = measured.reduce((n,r)=>n+r.native,0);
  const rest = rows.reduce((n,r)=>n+(r.native === null && r.rest !== null ? r.rest : 0),0);
  const other = measured.reduce((n,r)=>n+(r.rest !== null ? r.rest-r.native : 0),0);
  const unsplit = rows.reduce((n,r)=>n+(r.rest === null ? r.total-(r.native??0) : 0),0);
  if (measured.length) overview('同步执行',native,'cost');
  if (rest) overview('扣除构建后',rest,'remainder');
  if (other) overview('其他调用开销',other,'overhead');
  if (unsplit) overview('未拆分部分',unsplit,'unknown');
  byId('timing-summary').textContent = '首尾跨度 '+(seconds ? (span/1e9).toFixed(3)+' s' : ms(span)+' ms')+
    (builds ? ' · 启动库构建 '+(builds>=1e9 ? (builds/1e9).toFixed(3)+' s' : ms(builds)+' ms') : '');
  overview('调用间隔',gap,'gap');
  const origin = events[0].start_ns;
  const parts = document.createDocumentFragment();
  events.forEach((e,i) => paintLaunch(parts,e,origin,span,i,true));
  track.append(parts);
  byId('clock-axis').replaceChildren(...[0,.25,.5,.75,1].map(f =>
    el('span',seconds ? (f*span/1e9).toFixed(3)+' s' : ms(f*span)+' ms')));
  track.setAttribute('aria-label',Array.from(key.children,c=>c.textContent).join('，'));

  // Keep the raw launches in one table. Only expose extra measurements here.
  const extra = byId('breakdown');
  extra.replaceChildren();
  const inspect = i => active.inspect(i,true);
  function add(label,value,i) {
    const item = el('div','');
    const link = el('button','调用 '+ordinal(i));
    link.type = 'button';
    link.onclick = () => inspect(i);
    item.append(el('span',label),el('strong',value),link);
    extra.append(item);
  }
  if (gap) {
    let pos = 0, longest = 0;
    for (let i=1;i<events.length;i++) {
      const diff = events[i].start_ns - events[i-1].end_ns;
      if (diff > longest) { longest=diff; pos=i-1; }
    }
    add('最长间隔',ms(longest)+' ms · '+ordinal(pos)+' → '+ordinal(pos+1),pos);
  }
  if (known && builds) {
    const built = rows.filter(r => r.build);
    const max = built.reduce((a,b)=>b.build>a.build ? b : a);
    add('构建占调用累计',(100*builds/total).toFixed(1)+'% · '+built.length+' 次构建',max.i);
  }
  const top = active.top;
  add(active.metric.label+' · 累计最高',ms(top.sum)+' ms · '+top.calls.length+' 次',top.chosen.i);
  if (top.later.length) add('后续无构建 · '+active.metric.label+'中位数',ms(top.median)+' ms · '+top.later.length+' 次',top.chosen.i);
  byId('timings').hidden = !extra.childElementCount;
  byId('timings').open = false;
  byId('export-review').hidden = !!active.files;
  byId('export-message').hidden = true;
  byId('folder-export').open = false;
}

const implementation = e => e.selected === 'panel32' ? 'panel32 预编译库' : '原内核';
const decisions = new Map([
  ['eligible','已匹配'], ['shape','配置未匹配'], ['other_kernel','其他内核'], ['disabled','自动优化关闭']
]);
const decision = (e,i) => active.diagnosis?.selection?.[i+1]?.label || decisions.get(e.reason) || e.reason.replaceAll('_',' ');

function showLaunches(events) {
  const common = events.every(e => e.selected === events[0].selected);
  byId('common-path').hidden = !common;
  byId('common-path').textContent = common ? implementation(events[0]) : '';
  byId('launch-list').classList.toggle('common-path',common);
  byId('launch-list').classList.toggle('has-shapes', events.some(launchShape));
  const metric = active.metric = measurement(events);
  const costs = events.map((e,i)=>({i,...launchCost(e)}));
  const top = active.top = groupLaunches(events,costs,metric.key);
  const max = Math.max(...costs.map(c=>c[metric.key]));
  byId('scale').textContent = '0 – '+ms(max)+' ms';
  byId('cost-label').textContent = metric.label+' (ms)';
  byId('launch-list').dataset.metric = metric.key;
  byId('list-title').textContent = metric.key === 'native' ? '同步执行耗时' : '调用耗时';
  const marked = events.some(e=>'blocks' in e || 'block_status' in e);
  byId('metric-scope').textContent = (metric.key === 'rest' ? '已扣除启动库构建，' : '')+metric.scope+
    (marked ? ' 分块诊断含插桩开销。' : '');
  byId('cost-label').className = 'number '+metric.kind;
  const rows = document.createDocumentFragment();
  // Surface a short ID in the list only where the object alone is ambiguous.
  const firstIR = new Map(), sharedObjects = new Set();
  for (const event of events) {
    const object = event.compiled_object_sha256, key = artifactKey(event,'ttir');
    if (!firstIR.has(object)) firstIR.set(object,key);
    else if (firstIR.get(object) !== key) sharedObjects.add(object);
  }
  // One shared symbol is already the heading. Keep this column when it disambiguates IR.
  const missing = events.every(e => !text(e.kernel));
  const single = !missing && !sharedObjects.size && events.every(e => e.kernel === events[0].kernel);
  const heading = byId('launch-list').querySelector('.labels .kernel');
  heading.textContent = missing ? '执行文件 ID' : 'Triton 内核';
  heading.title = missing ? '实际执行文件的 SHA-256 前 10 位' : '';
  byId('launch-filter').placeholder = missing ? '编号或执行文件 ID' : '编号、尺寸或内核名称';
  byId('launch-list').classList.toggle('single-kernel',single);
  const entries = events.map((e,i) => {
    const button = el('button','','columns');
    const {total,build,rest,native} = costs[i];
    const value = costs[i][metric.key];
    const kernel = missing ? e.executed_sha256.slice(0,10) : text(e.kernel) ? e.kernel : '—';
    const symbol = el('span',kernel,'kernel');
    if (missing) symbol.title = 'SHA-256: '+e.executed_sha256;
    const showId = e.compile_id && sharedObjects.has(e.compiled_object_sha256);
    if (showId) {
      const label = el('small','Compile ID '+e.compile_id.slice(0,12),'compile-id');
      label.title = e.compile_id;
      symbol.append(label);
    }
    const shape = launchShape(e);
    const specialized = e.selected === 'panel32';
    const name = implementation(e);
    const track = el('span','','track');
    const bar = el('i','',metric.kind);
    bar.style.width = (value/max*100)+'%';
    track.append(bar);
    track.title = metric.label+' '+ms(value)+' ms · 分析内核';
    const reason = decision(e,i);
    const buildLabel = build === null ? '未记录' : build === 0 ? '未观察到' : ms(build)+' ms';
    const displayName = el('span',name,'name '+e.selected);
    displayName.title = active.diagnosis?.selection?.[i+1]?.detail || reason;
    const cost = el('span',ms(value),'number '+metric.kind);
    const more = el('span','分析 ›','inspect-link');
    button.setAttribute('aria-label','调用 '+ordinal(i)+'，'+kernel+'，'+(shape?.join('×')||'')+
      '，Triton-RISCV，'+name+'，'+metric.label+' '+ms(value)+' ms，查看源码');
    button.setAttribute('aria-pressed','false');
    button.title = '调用 '+ordinal(i)+' · 总计 '+ms(total)+' ms · 构建 '+buildLabel+
      (native !== null ? ' · 同步执行 '+ms(native)+' ms' : rest !== null ? ' · 扣除构建后 '+ms(rest)+' ms' : '');
    button.append(el('span',ordinal(i),'ordinal'),symbol,el('span',shape?.join('×') || '—','shape'),
      displayName,cost,track,more);
    button.onclick = () => active.inspect(i,false);
    rows.append(button);
    const search = [ordinal(i),kernel,shape?.join('x'),name,'Triton-RISCV',e.selected,e.reason,reason,
      specialized ? 'specialized' : '',e.compile_id,e.compiled_object_sha256,e.executed_sha256].join(' ').toLowerCase();
    return {button,search,specialized};
  });
  byId('rows').replaceChildren(rows);
  byId('rows').scrollTop = 0;
  stage = 'ttir';
  const deepLink = active.files ? null : /^#launch-([1-9]\d{0,4})$/.exec(location.hash);
  const linked = deepLink && Number(deepLink[1]) <= events.length;
  const index = linked ? Number(deepLink[1])-1 : top.chosen.i;
  byId('code-detail').open = false;
  selectLaunch(index);
  const setCase = setupLaunchFilter(entries);
  active.inspect = (i,clear) => {
    if (clear) setCase(null,null,'');
    if (selected !== i) selectLaunch(i);
    if (!active.files && !active.attention && location.hash !== '#fused')
      history.replaceState(null,'','#launch-'+(i+1));
    byId('launch-title').focus({preventScroll:true});
    byId('inspector').scrollIntoView({block:'start'});
  };
  byId('return-list').onclick = event => {
    event.preventDefault();
    entries[selected].button.focus({preventScroll:true});
    byId('launch-list').scrollIntoView({block:'start'});
  };
  showCosts(events);
  showAttention(active.attention,setCase);
  if (linked) byId('inspector').scrollIntoView({block:'start'});
}

function showRoutes(data) {
  byId('routes').hidden = !data;
  if (!data) return;
  byId('route-input').textContent = data.mnk.join(' × ')+' · '+data.dtype+' · '+data.threads+
    ' 线程 · 每次校验 '+data.checked_each.toLocaleString('en-US')+' 个输出 · 已排除 '+data.warmup_pairs+' 对预热';
  const stats = byId('route-stats');
  stats.replaceChildren();
  for (const [label,value] of [
    ['原版 A · 中位数', data.median_A_ms.toFixed(3)+' ms'],
    ['候选 B · 中位数', data.median_B_ms.toFixed(3)+' ms'],
    ['B 更快', data.faster_B_pairs+' / '+data.pairs+' 对'],
    ['逐对 A/B · 中位数', data.median_paired_ratio.toFixed(2)+'×']
  ]) {
    const metric = el('span',label);
    metric.append(el('strong',value));
    stats.append(metric);
  }
  const {AB,BA} = data.by_order;
  byId('route-order').textContent = '候选 B 先跑时中位数 '+BA.median_B_ms.toFixed(3)+' ms（'+BA.pairs+' 对），后跑时 '+AB.median_B_ms.toFixed(3)+' ms（'+AB.pairs+' 对）。'+
    '随机种子 '+data.seed;
}

function showRecording(recording) {
  byId('choose-phase').hidden = true;
  if (active?.files) URL.revokeObjectURL(active.trace);
  active = recording;
  resetSource();
  byId('timing-notice').textContent = active.notice || '';
  byId('timing-notice').hidden = !active.notice;
  const {run, files, name} = active, env = run.environment;
  showCounters(env);
  const measured = active.measured;
  byId('source-label').textContent = files ? '本地目录' : name;
  showRoutes(active.routes);
  const hasTiming = active.routes || active.attention || measured;
  byId('comparisons').hidden = !hasTiming;
  byId('comparisons').open = false;
  byId('diagnostic').open = false;
  byId('launch-info').open = false;
  byId('choose').hidden = !files;
  const missingNames = run.events.every(e => !text(e.kernel));
  byId('scope-label').textContent = [hasTiming ? '诊断与独立计时' : '仅诊断', missingNames && '内核名未记录'].filter(Boolean).join(' · ');
  byId('timing').hidden = !measured;
  byId('process-stats').replaceChildren();
  const pairing = byId('pairing');
  pairing.replaceChildren();
  if (measured) {
    // Only the paired measurement response establishes the scope of this match.
    const bound = Boolean(measured.binding);
    pairing.classList.toggle('limited', !bound);
    pairing.closest('details').open = !bound;
    pairing.append(
      el('strong', bound ? '已配对：' : '有限匹配：'),
      bound
        ? '脚本、线程、参数及运行时代码匹配，未核对输入内容。'
        : '仅核对脚本和线程数，未核对参数、运行时代码和输入内容。'
    );
    const delta = measured.median_change_percent;
    for (const [label, value] of [
      ['关闭优化 · 中位数', (measured.median_ns.off/1e9).toFixed(3)+' s'],
      ['开启优化 · 中位数', (measured.median_ns.on/1e9).toFixed(3)+' s'],
      ['耗时变化', (delta>0?'+':'')+delta.toFixed(2)+'%'],
      ['开启后更快', measured.auto_on_faster_pairs+' / '+measured.pairs+' 对']
    ]) {
      const metric = el('span', label);
      metric.append(el('strong',value));
      byId('process-stats').append(metric);
    }
  }
  active.trace = files ? URL.createObjectURL(files.get(traceFile)) : traceEndpoint;
  byId('trace').href = active.trace;
  byId('identity').open = false;
  const kernels = new Set(run.events.map(e => e.kernel));
  byId('program-name').textContent = active.routes ? '矩乘 · 同输入对照' :
    (kernels.size === 1 && run.events[0].kernel) || (files ? name : '调用分析');
  const threads = new Set(run.events.map(e => e.threads));
  byId('platform').textContent = [env.board,env.machine,'Triton-RISCV '+env.triton,
    threads.size === 1 && '线程设置 '+(run.events[0].threads || '运行时默认')].filter(Boolean).join(' · ');
  byId('platform').hidden = false;
  byId('new-recording').hidden = true;
  byId('recording').textContent = name;
  byId('verification').textContent = Object.keys(run.files).length+
    (files ? ' 个文件摘要匹配 · 未复核轨迹与清单的一致性' : ' 个文件已核验');
  const info = [
    ['Board',env.board],['Machine',env.machine],['Python',env.python],['Triton',env.triton],['PyTorch',env.torch],
    ['CPU affinity',env.affinity?.join?.(', ')],['OMP_NUM_THREADS',env.omp_num_threads],
    ['Script SHA-256',run.script_sha256],['Driver SHA-256',env.driver_sha256],
    ['Compiler SHA-256',env.compiler_sha256],['Adapter SHA-256',env.adapter_sha256],
    ['Trace SHA-256',run.files[traceFile]]
  ];
  byId('environment').replaceChildren(...info.filter(([,v]) => v != null).flatMap(([key,value]) => [el('dt',key),el('dd',value)]));
  byId('perfetto').hidden = byId('report').hidden = false;
  showLaunches(run.events);
}

// Opening the analysis tab is a choice of recordings, never an implicit replay.
async function listRecordings() {
  const status = byId('available-status');
  if (params.get('open') === 'folder') {
    byId('folder-help').hidden = false;
    byId('choose').textContent = '选择诊断目录';
    byId('new-recording').hidden = true;
    return;
  }
  byId('choose-phase').hidden = false;
  try {
    const response = await fetch('/api/k3-jobs', {cache:'no-store',signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw Error();
    const {jobs,active:running,offline} = await response.json();
    if (offline) {
      document.querySelector('.brand').href = '/program?open=phases';
      document.querySelector('.workspace-nav a[href="/collect"]').hidden = true;
      byId('new-recording').hidden = true;
      byId('program-name').textContent = '离线分析';
      status.textContent = '单个 JSON 用「导入阶段计时或对照」，例如 records/A.json。含 run.json 的文件夹用「导入已有录制」。';
      return;
    }
    const ready = jobs.filter(job => job.ready && ['complete','partial'].includes(job.status) && /^[0-9a-f]{32}$/.test(job.id));
    if (running) {
      const progress = el('a','查看录制进度 →');
      progress.href = '/collect';
      status.replaceChildren(progress);
    } else if (!ready.length) {
      status.textContent = '暂无可分析的录制。';
    }
    const dates = new Intl.DateTimeFormat('zh-CN',{dateStyle:'medium',timeStyle:'medium'});
    byId('available').replaceChildren(...ready.map(job => {
      const row = el('a','');
      row.href = '/program?run='+job.id;
      row.append(el('time',dates.format(new Date(job.started))), el('code',job.id.slice(0,8)),
        el('span',job.measured ? '诊断和计时' : job.status === 'partial' ? '计时不完整' : '仅诊断','muted'),
        el('strong','打开结果 →'));
      return row;
    }));
  } catch {
    status.textContent = '录制列表读取失败，请确认本机录制器已启动后刷新。';
  }
}

async function load(files) {
  if (loading) return;
  loading = true;
  byId('choose').disabled = true;
  byId('perfetto').disabled = true;
  byId('error').textContent = '';
  byId('progress').hidden = false;
  byId('progress').textContent = '正在核验录制…';
  try {
    const recording = files ? await folderRecording(files) : await serverRecording();
    if (recording) showRecording(recording);
    else await listRecordings();
  } catch (err) {
    const reason = err instanceof SyntaxError ? '录制文件的 JSON 格式有误。' : err.message;
    byId('error').textContent = reason+(active ? ' 仍显示上一次打开的录制。' : '');
    if (!active && !files) await listRecordings();
  } finally {
    byId('empty').hidden = Boolean(active);
    byId('choose').disabled = byId('perfetto').disabled = false;
    byId('progress').hidden = true;
    loading = false;
  }
}

byId('choose').onclick = () => byId('folder').click();
const phaseView = byId('phase-view');
let phaseResize, phaseFile;
byId('phase-export').onclick = () => {
  if (!phaseFile) return;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([phaseView.srcdoc],{type:'text/html;charset=utf-8'}));
  link.download = 'comparison-'+phaseFile.name.replace(/\.json$/i,'')+'.html';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
};
byId('phase-trace').onclick = async () => {
  const current = phaseFile;
  if (!current) return;
  byId('error').textContent = '';
  try {
    await openK3Trace('/api/phase-trace', byId('phase-trace').textContent.replace(' ↗',''), current);
  } catch {
    if (current===phaseFile) byId('error').textContent = '无法打开对照轨迹，请检查文件及浏览器弹窗设置。';
  }
};
phaseView.onload = () => {
  if (phaseView.hidden || !phaseView.contentDocument?.body) return;
  const body = phaseView.contentDocument.body;
  phaseResize?.disconnect();
  phaseResize = new ResizeObserver(() => {
    phaseView.style.height = Math.ceil(body.getBoundingClientRect().height)+2+'px';
  });
  phaseResize.observe(body);
};
byId('back-to-list').onclick = () => {
  phaseResize?.disconnect();
  phaseFile = null;
  byId('phase-export').hidden = byId('phase-trace').hidden = true;
  phaseView.hidden = byId('back-to-list').hidden = true;
  phaseView.removeAttribute('srcdoc');
  byId('empty').hidden = byId('choose').hidden = false;
  const offline = document.querySelector('.workspace-nav a[href="/collect"]').hidden;
  byId('new-recording').hidden = offline;
  byId('program-name').textContent = offline ? '离线分析' : '录制结果';
  byId('error').textContent = '';
};
byId('choose-phase').onclick = () => byId('phase-file').click();
byId('phase-file').onchange = async event => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file || loading) return;
  const error = byId('error');
  error.textContent = '';
  if (!file.size || file.size > 8*MiB) {
    error.textContent = '请选择不超过 8 MiB 的阶段计时或对照 JSON。';
    return;
  }
  byId('back-to-list').disabled = byId('choose').disabled = byId('choose-phase').disabled = true;
  byId('phase-trace').disabled = byId('phase-export').disabled = true;
  try {
    const response = await fetch('/api/phases',{method:'POST',body:file,
      headers:{'Content-Type':'application/json','X-Ruyi-Capture':'1'}});
    if (!response.ok || !response.headers.get('content-type')?.startsWith('text/html')) throw Error();
    // Open an independent, self-contained report. Never attach another
    // recording's worker data to the currently selected launch.
    const page = await response.text();
    phaseFile = file;
    const scope = response.headers.get('X-Ruyi-Trace');
    byId('phase-export').hidden = false;
    byId('phase-trace').hidden = !['workers','calls'].includes(scope);
    byId('phase-trace').textContent = scope==='workers' ? 'Perfetto · 线程诊断 ↗' : 'Perfetto · 复测调用 ↗';
    byId('empty').hidden = byId('choose').hidden = byId('new-recording').hidden = true;
    byId('program-name').textContent = file.name;
    phaseView.hidden = byId('back-to-list').hidden = false;
    phaseView.srcdoc = page;
  } catch {
    error.textContent = '文件未通过校验。请使用编译器对照、阶段计时、同输入复测或 K3 矩乘对照 JSON。' +
      (phaseView.hidden ? '' : '仍显示上一次导入的对照。');
  } finally {
    byId('back-to-list').disabled = byId('choose').disabled = byId('choose-phase').disabled = false;
    byId('phase-trace').disabled = byId('phase-export').disabled = false;
  }
};
byId('warm-trace').onclick = async () => {
  const source = active;
  if (!source?.attention) return;
  byId('error').textContent = '';
  try { await openK3Trace(programEndpoint+'/warm.pftrace','K3 FP32 SDPA | warm Python calls'); }
  catch (err) { if (source === active) byId('error').textContent = err.message; }
};
byId('process-trace').onclick = async () => {
  if (!active?.measured) return;
  try { await openK3Trace(programEndpoint+'/samples.pftrace','K3 | Full process times'); }
  catch (err) { byId('error').textContent = err.message; }
};
byId('folder').onchange = event => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  if (files.length) load(files);
};
byId('perfetto').onclick = async () => {
  const source = active;
  byId('error').textContent = '';
  try {
    await openK3Trace(source.trace,'Triton CPU | Diagnostic launches | '+source.run.script_sha256.slice(0,12));
  } catch (err) {
    if (active === source) byId('error').textContent = err.message+' You can also download the trace and open it in Perfetto.';
  }
};
load();
