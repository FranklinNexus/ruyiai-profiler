// Grid rows follow x/y/z loop order. The thread index belongs to this OpenMP
// team, not a Linux CPU id. Instruction locations are static search hits.
const $ = id => document.getElementById(id);
const counters = new Map([
  ['cycles','周期'],['instructions','完成的指令'],['cache_references','缓存访问'],
  ['cache_misses','缓存未命中'],['stalled_frontend','前端停顿'],['stalled_backend','后端停顿']
]);
const states = new Map([
  ['counted','读到正值'],['zero','零值，待核实'],['denied','无权限'],
  ['unsupported','不支持该配置'],['not_running','无有效计数时段'],['unavailable','不可用']
]);
const workerStates = new Map([
  ['ok','有效'],['denied','无权限'],['unsupported','不支持'],['unavailable','不可用'],
  ['not_running','未调度'],['multiplexed','仅部分时段运行'],['invalid','记录异常']
]);
function checkGroups(groups, count, span) {
  if (!Array.isArray(groups) || groups.length!==count) throw Error('工作线程计数与网格不符。');
  for (const row of groups) {
    if (!Array.isArray(row) || row.length!==5 || !workerStates.has(row[0]) ||
        row.slice(1).some(v=>!Number.isSafeInteger(v) || v<0)) throw Error('工作线程计数格式无效。');
    const [status,cycles,insns,enabled,running] = row;
    const complete = running>0 && running===enabled;
    const partial = status==='multiplexed' ? running>0 && running<enabled :
      running===0 && (status==='not_running' || enabled===0);
    if (enabled>span || (status==='ok' ? !complete : !partial || cycles || insns))
      throw Error('工作线程计数与调度时间不符。');
  }
}
function groupLabel([status,cycles,insns,enabled,running]) {
  if (status==='ok') return cycles.toLocaleString()+' 周期 · '+insns.toLocaleString()+' 条指令'+
    (cycles && insns ? '' : ' · 零值待核实');
  const detail = status==='multiplexed' ? '（'+running+' / '+enabled+' ns）' : '';
  return '硬件计数'+workerStates.get(status)+detail;
}
const reasons = new Map([
  ['unavailable','未取得完整记录'],['grid_limit','单次网格超过 1,024 块'],
  ['invalid','时间戳未通过核验'],['budget','超过本次录制的 8,192 块存储上限']
]);
function element(tag,text,style) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (style) el.className = style;
  return el;
}

export function validateGrid(events,env) {
  if ('pmu_probe' in env) {
    const p = env.pmu_probe;
    if (!p || typeof p !== 'object' || Object.keys(p).length !== counters.size ||
        [...counters.keys()].some(k=>!states.has(p[k]))) throw Error('硬件计数器状态无效。');
  }
  let remaining = 8192;
  for (const e of events) {
    if (!e || typeof e !== 'object') throw Error('无效的调用记录。');
    if ('block_status' in e && (!reasons.has(e.block_status) || 'blocks' in e)) throw Error('分块状态无效。');
    if (!('blocks' in e)) {
      if ('worker_counters' in e) throw Error('工作线程计数缺少分块记录。');
      continue;
    }
    const {blocks,grid,execution:w} = e;
    if (e.selected !== 'original' || !w || !Array.isArray(blocks) || !blocks.length ||
        blocks.length>1024 || (remaining-=blocks.length)<0 || !Array.isArray(grid) ||
        blocks.length!==grid[0]*grid[1]*grid[2]) throw Error('内核记录与计算块数量不符。');
    if ('worker_counters' in e) checkGroups(e.worker_counters,blocks.length,w.end_ns-w.start_ns);
    const ends = new Map();
    for (const row of blocks) {
      if (!Array.isArray(row) || row.length!==3 || !row.every(Number.isSafeInteger))
        throw Error('分块记录无效。');
    }
    for (const [t,a,b] of [...blocks].sort((u,v)=>u[1]-v[1])) {
      if (t<0 || t>=(e.threads || 65536) || a<(ends.get(t) || 0) || a>=b || b>w.end_ns-w.start_ns)
        throw Error('计算块越界或同一线程的区间重叠。');
      ends.set(t,b);
    }
  }
}

const time = n => n < 1000 ? n+' ns' : n < 1e6 ? (n/1000).toFixed(2)+' µs' : (n/1e6).toFixed(3)+' ms';
export function showGrid(event) {
  const root = $('grid-view');
  root.replaceChildren();
  root.hidden = !event.blocks && !event.block_status;
  if (!event.blocks) {
    if (event.block_status) root.textContent = '分块计时不可用 · '+reasons.get(event.block_status);
    return;
  }
  const span = event.execution.end_ns-event.execution.start_ns;
  const rows = event.blocks.map(([thread,a,b],id)=>({thread,a,b,id}));
  const first = Math.min(...rows.map(r=>r.a));
  const last = Math.max(...rows.map(r=>r.b));
  const longest = rows.reduce((x,y)=>x.b-x.a >= y.b-y.a ? x : y);
  const threads = [...new Set(rows.map(r=>r.thread))].sort((a,b)=>a-b);
  const heading = element('div','','grid-heading');
  heading.append(element('h3','计算块时间线'),element('span',threads.length+' 个线程 · '+rows.length+' 块 · 含插桩开销'),
    element('span','最后结束','grid-legend'));
  const lanes = element('div','','grid-lanes');
  const ends = [];
  const info = element('p','','block-info');
  info.setAttribute('role','status');
  let current;
  function select(button,text) {
    current?.setAttribute('aria-pressed','false');
    button.setAttribute('aria-pressed','true');
    current = button;
    info.textContent = text;
  }
  const [,ny,nz] = event.grid;
  for (const thread of threads) {
    const lane = element('div','','grid-lane');
    const rail = element('div','','grid-rail');
    const tasks = rows.filter(r=>r.thread===thread).sort((x,y)=>x.a-y.a);
    ends.push(tasks.at(-1).b);
    for (const task of tasks) {
      const {a,b,id} = task;
      const xyz = [Math.floor(id/(ny*nz)),Math.floor(id/nz)%ny,id%nz];
      const label = '线程 '+thread+' · 块 ('+xyz.join(', ')+') · '+time(a)+' – '+time(b)+
        ' · 耗时 '+time(b-a)+(task===longest?' · 单块最长':'')+(b===last?' · 最后结束':'')+
        (event.worker_counters ? ' · '+groupLabel(event.worker_counters[id]) : '');
      const button = element('button','',b===last?'grid-end':'');
      button.type = 'button';
      button.title = label;
      button.setAttribute('aria-label',label);
      button.setAttribute('aria-pressed','false');
      button.style.left = a/span*100+'%';
      button.style.width = (b-a)/span*100+'%';
      button.onclick = () => select(button,label);
      if (task===longest) select(button,label);
      rail.append(button);
    }
    lane.append(element('span','线程 '+thread),rail,element('span',time(tasks.at(-1).b)));
    lanes.append(lane);
  }
  const axis = element('div','','grid-lane');
  const ticks = element('div','','grid-heading');
  ticks.append(element('span','0'),element('span',time(Math.round(span/2))),element('span',time(span)));
  axis.append(element('span','同步执行'),ticks,element('span','结束时刻'));
  const summary = element('div','','grid-heading grid-summary');
  for (const [label,value] of [['首块开始前',first],['首块开始至末块结束',last-first],
    ['末块结束至返回',span-last],['各线程结束时差',threads.length>1 ? last-Math.min(...ends) : null]]) {
    if (value === null) continue;
    const stat = element('span',label+' ');
    stat.append(element('strong',time(value)));
    if (label==='各线程结束时差') stat.title = '有记录的线程中，最早和最晚完成最后一块的时刻之差。不能直接视作等待耗时。';
    summary.append(stat);
  }
  root.append(heading,summary,lanes,axis,info);
  if (event.worker_counters) {
    const groups = event.worker_counters;
    const counts = new Map();
    for (const [status,cycles,insns] of groups) {
      const key = status==='ok' && !(cycles && insns) ? '零值待核实' : workerStates.get(status);
      counts.set(key,1+(counts.get(key)||0));
    }
    const coverage = Array.from(counts,([key,n])=>key+' '+n+' 块').join('，');
    const note = element('div','','grid-heading worker-stat');
    note.append(element('strong','工作线程计数 · '+coverage));
    if (counts.get('有效')===groups.length) {
      const total = i => groups.reduce((sum,g)=>sum+BigInt(g[i]),0n).toLocaleString();
      note.append(element('span','各块合计 '+total(1)+' 周期 · '+total(2)+' 条指令'));
    }
    note.append(element('span','用户态计数含计时探针，无法换算成读取或乘加耗时。'));
    root.append(note);
  }
}

export function showCounters(env) {
  const box = $('pmu'), values = $('probe-values');
  box.hidden = !env.pmu_probe;
  box.open = false;
  values.replaceChildren();
  if (!box.hidden) {
    for (const [key,label] of counters)
      values.append(element('dt',label),element('dd',states.get(env.pmu_probe[key])));
  }
}

// Restrict navigation to one symbol. Never treat a helper, PLT entry,
// stack save or an instruction in a substituted .obj as the executed kernel.
export function indexOperations(lines,symbol) {
  const found = {};
  if (!symbol) return found;
  let inside = false, seen = false;
  // Keep a bounded neighborhood of the first compute/reduction. File order
  // alone establishes neither a dependency nor the dynamic instruction path.
  let recent = [], nearby = [], anchor;
  for (const [index,line] of lines.entries()) {
    const header = /^\s*[\da-f]+ <([^>]+)>:\s*$/i.exec(line);
    if (header) {
      inside = header[1] === symbol;
      if (inside && seen) return {};
      if (inside) seen = true;
      continue;
    }
    if (!inside) continue;
    const op = /^\s*([\da-f]+):\s+(?:[\da-f]{4,16}|(?:[\da-f]{2}\s+){1,7}[\da-f]{2})\s+([a-z][\w.]*)\s+([^;#]*)/i.exec(line);
    if (!op) continue;
    const [,address,mnemonic,operands] = op;
    let kind;
    if (/^v(?:fw?|w)?red(?:o?sum|usum|maxu?|minu?|and|or|xor)\.vs$/.test(mnemonic)) kind = 'reduce';
    else if (/^(?:smt\.vfwmadot|v(?:f|fw|w)?m(?:acc|add)\.(?:vf|vv|vx)|fmadd\.[sdh])$/.test(mnemonic)) kind = 'compute';
    else {
      if (/\(\s*(sp|x2)\s*\)/.test(operands)) continue;
      const vector = /^v([ls])(?:(?:s|ux|ox)?(?:seg[2-8])?e(?:i)?(?:8|16|32|64)(?:ff)?|[1248]r(?:e(?:8|16|32|64))?)\.v$/.exec(mnemonic);
      const scalar = /^f?([ls])(?:b|bu|h|hu|w|wu|d)$/.exec(mnemonic);
      if (!vector && !scalar) continue;
      kind = (vector || scalar)[1]==='l' ? 'load' : 'store';
    }
    const item = {index,mnemonic,address,kind};
    if (!found[kind] || (kind==='compute' && mnemonic==='smt.vfwmadot' && found.compute.mnemonic!==mnemonic) ||
        (['load','store'].includes(kind) && mnemonic.startsWith('v') && !found[kind].mnemonic.startsWith('v')))
      found[kind] = item;
    recent = recent.filter(r=>index-r.index<=16);
    recent.push(item);
    const focus = found.compute || found.reduce;
    if (anchor!==focus) {
      anchor = focus;
      nearby = [...recent];
    } else if (anchor && index-anchor.index<=96) nearby.push(item);
  }
  if (anchor) {
    const load = nearby.filter(r=>r.kind==='load' && r.index<anchor.index).at(-1);
    const store = nearby.find(r=>r.kind==='store' && r.index>anchor.index);
    if (load) found.load = load;
    if (store) found.store = store;
    if (load || store) found.nearby = nearby.filter(r=>!store || r.index<=store.index);
  }
  return found;
}

export function showOperations(event,ops,message,jump) {
  const root = $('operation-list');
  const context = $('op-context');
  context.hidden = true;
  context.open = false;
  context.querySelector('div').replaceChildren();
  root.replaceChildren();
  $('op-scope').textContent = event.blocks ? '块内读写和计算合并计时' : '未采集分项耗时';
  const note = $('op-note');
  note.textContent = message;
  if (!ops) return;
  const mul = ops.compute?.mnemonic;
  const compute = mul==='smt.vfwmadot' ? ['矩阵乘加','MMA'] :
    mul?.startsWith('v') ? ['向量乘加','Vector'] : ['乘加',mul ? 'FMA' : 'FMA / MMA'];
  const labels = [['load','读取','Load']];
  if (ops.compute || !ops.reduce) labels.push(['compute',...compute]);
  if (ops.reduce) labels.push(['reduce','归约','Reduce']);
  labels.push(['store','存储','Store']);
  for (const [key,title,en] of labels) {
    const hit = ops[key];
    const row = element('button','','op-item');
    row.type = 'button';
    row.dataset.op = key;
    const heading = element('strong',title);
    heading.append(element('small',en));
    row.append(heading,element('code',hit ? hit.mnemonic+'  ↗' : '未匹配'));
    row.disabled = !hit;
    if (hit) {
      row.title = '查看反汇编 0x'+hit.address;
      row.onclick = () => jump(hit);
    }
    root.append(row);
  }
  note.textContent = Object.keys(ops).length
    ? '定位执行文件中的指令。未测各指令的执行次数与耗时。'
    : '当前符号未匹配到可定位的指令。可展开下方反汇编核对。';
  if (ops.nearby) {
    context.hidden = false;
    const anchor = ops.compute || ops.reduce;
    context.querySelector('summary').textContent = '查看 '+anchor.mnemonic+' 附近的读写与计算';
    for (const item of ops.nearby) {
      const b = element('button','0x'+item.address+' '+item.mnemonic,item.kind);
      b.type = 'button';
      b.onclick = () => jump(item);
      if (item===anchor) b.classList.add('focus');
      context.querySelector('div').append(b);
    }
    note.textContent = '按汇编位置匹配，未验证数据依赖、执行次数和分项耗时。';
  }
}
