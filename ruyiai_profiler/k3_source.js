// Local, read-only source navigation. Locations identify code, never samples.
const $ = id => document.getElementById(id);
function item(tag, text, cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
const operations = new Map([
  ['load','读取'],['store','写回'],['dot','矩阵乘加'],['dot_scaled','矩阵乘加'],
  ['reduce','归约'],['atomic_rmw','原子操作'],['atomic_cas','原子操作'],
  ['scan','扫描'],['gather','索引读取'],['exp','指数'],['exp2','指数'],['sqrt','平方根'],
  ['addf','加法'],['mulf','乘法'],['divf','除法'],['subf','减法'],['trans','转置']
]);

// Follow direct locations and named aliases. Redacted callsites or fused
// locations can denote multiple files. Do not fabricate a frame for them.
export function positions(ir, kernel) {
  const lines = ir.split(/\r?\n/), aliases = new Map(), points = [];
  const symbols = [...ir.matchAll(/^\s*tt\.func public @(\w+)\(/gm)];
  if (!kernel || symbols.length !== 1 || symbols[0][1] !== kernel) return {};
  for (const line of lines) {
    const def = line.match(/^(#loc\d*) = loc\((.*)\)$/);
    if (def) aliases.set(def[1],aliases.has(def[1]) ? null : def[2]);
  }
  function resolve(loc) {
    for (let n=0; loc && n<12; n++) {
      const direct = loc.match(/^"[^"]+":(\d{1,8}):\d+$/);
      if (direct) return Number(direct[1]);
      const named = loc.match(/^"[^"]+"\((#loc\d*)\)$/);
      loc = aliases.get(named ? named[1] : loc);
    }
  }
  let inside = false, first;
  for (const line of lines) {
    if (/^\s*tt\.func public /.test(line)) inside = true;
    if (!inside) continue;
    const loc = resolve(line.match(/ loc\((.+)\)\s*$/)?.[1]);
    if (/^  } loc\(/.test(line)) { first = loc; break; }
    const op = line.match(/(?:^|\s)(?:tt|arith|math)\.(\w+)\b/);
    if (loc && op && operations.has(op[1]) && points.length < 512)
      points.push({line:loc, op:op[1], name:operations.get(op[1]), ir:line.trim().slice(0,500)});
  }
  return {first, points};
}

function matches(file, event, first) {
  if (!event.kernel) return false;
  const definitions = file.text.split(/\r?\n/).flatMap((line,i) =>
    line.match(/^\s*def\s+(\w+)\s*\(/)?.[1] === event.kernel ? [i+1] : []);
  if (definitions.length !== 1 || (first && definitions[0] !== first)) return false;
  file.line = definitions[0];
  return true;
}

function panelPoints(lines) {
  const patterns = [
    ['读取',/^\s*vle16\.v\s/],['矩阵乘加',/^\s*smt\.vfwmadot\s/],['写回',/^\s*vsuxei16\.v\s/],
    ['打包 B',/^\s*our_pack_b16\(/],['打包 A',/^\s*our_pack_a16\(/],['线程同步',/ctx->sync\(/],
    ['矩阵乘加',/^\s*our_a100_16x32\(/],['提交任务',/stream\.launch\(/],['等待返回',/fut\.sync\(/]
  ];
  return patterns.map(([name,re])=>({name,line:lines.findIndex(s=>re.test(s))+1})).filter(p=>p.line);
}

function listing(file, points, initial) {
  const rows = file.text.split(/\r?\n/);
  // Keep DOM bounded even for a long source file. Navigation reloads a window.
  const pre = item('pre','');
  pre.tabIndex = 0;
  pre.setAttribute('aria-label',file.name);
  const code = item('code','');
  pre.append(code);
  $('source-view').replaceChildren(pre);
  const unique = new Map();
  for (const point of points) {
    if (point.line < 1 || point.line > rows.length) continue;
    const existing = unique.get(point.line);
    if (!existing) unique.set(point.line,{...point});
    else if (!existing.name.split(' / ').includes(point.name)) {
      existing.name += ' / '+point.name;
      existing.ir = [existing.ir,point.ir].filter(Boolean).join('\n');
    }
  }
  const links = $('source-links');
  function jump(n) {
    const start = Math.max(0,n-151), end = Math.min(rows.length,n+150);
    const frag = document.createDocumentFragment();
    for (let i=start; i<end; i++) {
      const row = item('span','','source-row');
      row.dataset.line = i+1;
      if (i+1 === n) row.classList.add('current');
      row.append(item('span',String(i+1),'line-number'),document.createTextNode(rows[i]+'\n'));
      frag.append(row);
    }
    code.replaceChildren(frag);
    pre.scrollTop = Math.max(0,n-1-start-3)*parseFloat(getComputedStyle(pre).lineHeight);
    pre.scrollLeft = 0;
    for (const b of links.children) b.setAttribute('aria-pressed',String(b.dataset.line === String(n)));
  }
  for (const point of [...unique.values()].slice(0,24)) {
    const b = item('button',point.name+' L'+point.line);
    b.type = 'button';
    b.dataset.line = point.line;
    b.title = point.ir || '定位源码行';
    b.onclick = () => jump(point.line);
    links.append(b);
  }
  links.hidden = !links.childElementCount;
  jump(unique.keys().next().value || initial || 1);
}

function showIr(points) {
  const table = item('div','','ir-locations');
  for (const p of points.slice(0,16)) {
    const r = item('div','');
    r.append(item('span','L'+p.line), item('strong',p.name), item('code',p.ir));
    table.append(r);
  }
  $('source-view').replaceChildren(table);
}

let serial = 0;
export function resetSource() {
  serial++;
  $('source-file').replaceChildren();
  $('source-links').replaceChildren();
  $('source-links').hidden = true;
  $('source-view').replaceChildren();
  $('source-message').textContent = '';
  $('source-input').onchange = null;
}

export async function inspectSource(active, index, endpoint, readIR) {
  resetSource();
  const token = serial, event = active.run.events[index], special = event.selected === 'panel32';
  const message = $('source-message'), label = $('source-file'), link = $('source-link');
  link.hidden = special;
  link.disabled = true;
  link.onclick = () => $('source-input').click();
  message.textContent = '正在核对源码…';
  const source = async () => {
    if (active.files) return null;
    const reply = await fetch(endpoint+'/source/'+(index+1),{cache:'no-store',headers:{'X-Ruyi-Capture':'1'}});
    if (!reply.ok) return null;
    const data = await reply.json();
    if (data.trace !== active.run.files['trace.pftrace'] || data.executed !== event.executed_sha256) return null;
    return data;
  };
  const [data, ir] = await Promise.all([source().catch(()=>null),
    special ? null : readIR().catch(()=>null)]);
  if (token !== serial) return;
  if (special) {
    if (!data?.files?.length) {
      message.textContent = '本次执行 panel32 预编译库。未关联库源码，可在下方查看实际执行文件的反汇编。';
      return;
    }
    message.textContent = '按执行库版本关联构建源码。以下位置没有单独计时。';
    const open = file => {
      for (const b of label.children) b.setAttribute('aria-pressed',String(b.textContent === file.name));
      $('source-links').replaceChildren();
      listing(file,panelPoints(file.text.split(/\r?\n/)),1);
    };
    for (const file of data.files) {
      const b = item('button',file.name);
      b.type = 'button';
      b.onclick = () => open(file);
      label.append(b);
    }
    open(data.files[0]);
    return;
  }
  const {first,points=[]} = positions(ir || '',event.kernel);
  // IR locations can refer to inlined helpers in another file. Avoid mapping
  // them onto unrelated lines with the same number in the kernel file.
  const intrinsics = {load:'load',store:'store',dot:'dot',dot_scaled:'dot_scaled',atomic_rmw:'atomic_',
    atomic_cas:'atomic_cas',gather:'gather',trans:'trans'};
  const aligns = (p,lines) => !intrinsics[p.op] || (lines[p.line-1]||'').includes(intrinsics[p.op]);
  const draw = (file,kind) => {
    label.textContent = file.name;
    message.textContent = ({kernel:'与录制的内核文件摘要一致',script:'与录制的入口脚本摘要一致',
      reference:'本机参考文件，版本未核实'})[kind]+'。'+
      (points.length ? '行号来自 Triton IR，未采集逐行耗时。' : '未记录可用的操作行号。');
    $('source-links').replaceChildren();
    const lines = file.text.split(/\r?\n/);
    const end = lines.findIndex((s,i)=>i+1>file.line && /^(?:def |class |@)/.test(s));
    listing(file,points.filter(p=>p.line>=file.line && (end<0 || p.line<=end) && aligns(p,lines)),file.line);
  };
  const matchKind = f => {
    if (event.kernel_source_sha256 && f.digest !== event.kernel_source_sha256) return null;
    if (!matches(f,event,first)) return null;
    if (event.kernel_source_sha256) return 'kernel';
    if (f.digest === active.run.script_sha256) return 'script';
    const lines = f.text.split(/\r?\n/);
    const checks = points.filter(p=>intrinsics[p.op]);
    return first && checks.length && checks.every(p=>aligns(p,lines)) ? 'reference' : null;
  };
  link.disabled = !event.kernel;
  $('source-input').onchange = async ev => {
    const file = ev.target.files[0];
    ev.target.value = '';
    if (!file) return;
    try {
      if (!file.size || file.size > 1024*1024 || !/\.py$/i.test(file.name)) throw Error('请选择 1 MiB 以内的 Python 内核文件。');
      const bytes = await file.arrayBuffer();
      const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
      if (token !== serial) return;
      const f = {name:file.name,text:new TextDecoder('utf-8',{fatal:true}).decode(bytes),digest};
      const kind = matchKind(f);
      if (!kind) throw Error('文件与录制的内核、定义行或摘要不符，未切换源码。');
      active.localSource = f;
      draw(f,kind);
    } catch (err) {
      if (token === serial) {
        message.querySelector('.link-error')?.remove();
        message.append(item('span',' '+err.message,'link-error'));
      }
    }
  };
  const local = active.localSource, kind = local && matchKind(local);
  if (kind) draw(local,kind);
  else if (data?.files?.length && (data.match !== 'reference' || matchKind(data.files[0]) === 'reference'))
    draw(data.files[0],data.match);
  else {
    label.textContent = event.kernel || '';
    message.textContent = points.length ? '未关联源码。下方为 Triton IR 标注的源码行，未采集逐行耗时。'
      : '缺少可定位的源码信息。可在下方检查录到的编译文件与汇编。';
    showIr(points);
  }
}
