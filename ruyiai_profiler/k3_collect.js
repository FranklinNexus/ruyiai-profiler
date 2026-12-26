const byId = id => document.getElementById(id);
const form = byId('collect-form');
const labels = {
  running:'录制中', fetching:'下载中', measuring:'计时中', complete:'已完成',
  partial:'已录制，计时不完整', failed:'失败', interrupted:'已中断'
};
const validId = id => typeof id === 'string' && /^[0-9a-f]{32}$/.test(id);
const dateFormat = new Intl.DateTimeFormat('zh-CN',{
  day:'2-digit', month:'2-digit', year:'numeric', hour:'2-digit', minute:'2-digit', second:'2-digit'
});
// Only remember an opaque ID for this navigation entry, never the command.
let focusedId = validId(history.state?.recording) ? history.state.recording : null;
function follow(id) {
  focusedId = id;
  history.replaceState({recording:id}, '');
}
let connected = false, posting = false, active = null, timer, revision = 0, previous = '', lastState;

function node(tag, value, style) {
  const item = document.createElement(tag);
  item.textContent = value;
  if (style) item.className = style;
  return item;
}

function updatePlan() {
  byId('counter-option').hidden = !byId('blocks').checked;
  if (!byId('blocks').checked) byId('counters').checked = false;
  const pairs = Number(byId('pairs').value);
  const total = pairs ? 3 + 2 * pairs : 1;
  byId('run-count').textContent = '执行 '+total+' 次脚本';
  byId('breakdown').textContent = pairs
    ? '1 次诊断、2 次预热、'+(pairs*2)+' 次整进程计时。'
    : '';
  byId('defaults').textContent = byId('threads').selectedOptions[0].textContent+
    (byId('counters').checked ? ' · 分块计时与计数' :
      byId('blocks').checked ? ' · 原内核分块计时' : byId('auto').checked ? ' · panel32' : '')+
    ' · '+(pairs ? pairs+' 组计时' : '仅诊断');
  const hint = byId('thread-help');
  hint.hidden = !byId('auto').checked && !pairs;
  hint.textContent = byId('threads').value === '0'
    ? '部分矩乘专项仅验证了 8 线程。使用默认设置时可能执行原版。'
    : '8 线程下仍需匹配尺寸、编译对象和数据布局。';
  byId('confirmation').hidden = !pairs;
  byId('confirm').required = !!pairs;
  byId('confirm-text').textContent = '我确认脚本可按此设置重复运行 '+total+' 次。';
}

let parseTimer, pending, previewed = '';
function plan() {
  return {
    command:byId('command').value,
    threads:Number(byId('threads').value),
    auto:byId('auto').checked,
    blocks:byId('blocks').checked,
    counters:byId('counters').checked,
    pairs:Number(byId('pairs').value)
  };
}

function controls() {
  const locked = !connected || posting || !!active;
  byId('submit').disabled = locked || !previewed || previewed !== byId('command').value ||
    (byId('confirm').required && !byId('confirm').checked);
  const completed = !!byId('jobs').querySelector('.latest-ready');
  byId('submit').textContent = posting ? '提交中…' : active ? '录制中…' :
    completed && previewed ? '再次录制' : '开始录制';
  for (const field of form.elements) {
    if (field !== byId('submit')) field.disabled = posting || !!active;
  }
  byId('auto').disabled ||= byId('blocks').checked;
  byId('blocks').disabled ||= byId('auto').checked;
  byId('counters').disabled ||= !byId('blocks').checked;
  for (const button of document.querySelectorAll('button.recover')) button.disabled = locked;
}

function validateCommand() {
  clearTimeout(parseTimer);
  pending?.abort();
  pending = null;
  const field = byId('command');
  const command = field.value;
  previewed = '';
  byId('preview').hidden = true;
  byId('preview-script').textContent = '';
  byId('tokens').replaceChildren();
  byId('clear-command').hidden = !command;
  byId('command-error').textContent = '';
  byId('parse-state').textContent = '';
  field.removeAttribute('aria-invalid');
  controls();
  if (!command.trim()) return;
  parseTimer = setTimeout(async () => {
    const request = new AbortController();
    pending = request;
    const timeout = setTimeout(() => request.abort(), 5000);
    const stale = () => field.value !== command || request !== pending;
    byId('parse-state').textContent = '正在解析命令';
    try {
      const response = await fetch('/api/command-preview',{
        method:'POST', headers:{'Content-Type':'application/json','X-Ruyi-Capture':'1'},
        body:JSON.stringify(plan()), signal:request.signal, cache:'no-store'
      });
      const data = await response.json();
      if (stale()) return;
      if (!response.ok) {
        field.setAttribute('aria-invalid','true');
        byId('parse-state').textContent = '';
        byId('command-error').textContent = messages.get(data.error) || data.error || '请核对命令。';
        return;
      }
      byId('preview-script').textContent = data.script;
      byId('preview-args').hidden = !data.arguments.length;
      byId('tokens').replaceChildren(...data.arguments.map(arg => node('code',arg)));
      byId('preview').hidden = false;
      byId('parse-state').textContent = '已解析脚本和 '+data.arguments.length+' 个参数';
      previewed = command;
    } catch {
      if (!stale()) {
        byId('parse-state').textContent = '';
        byId('command-error').textContent = '本机录制器连接失败，修改命令可重试。';
      }
    } finally {
      clearTimeout(timeout);
      if (!stale()) controls();
    }
  },220);
}

const phases = ['running','fetching','measuring'];
const phaseLabels = ['录制','下载','计时'];
const phaseNotes = [
  '正在连接 K3 并执行一次诊断，请勿重复提交。',
  '脚本已完成，正在下载并校验文件。',
  '正在独立计时，对比关闭与启用专项优化的完整执行时间。'
];
const clock = seconds => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');

function showTiming(job) {
  const view = document.querySelector('.progress-time');
  if (!view || !job || !Number.isFinite(job.elapsed_s)) return;
  view.hidden = false;
  view.firstChild.textContent = Number.isFinite(job.stage_elapsed_s)
    ? '本阶段 '+clock(job.stage_elapsed_s) : '';
  view.lastChild.textContent = '总计 '+clock(job.elapsed_s);
}

// Preview only a recording actively followed in this view. Tiles encode launch order, not duration.
async function showPreview(row, job) {
  try {
    const response = await fetch('/api/recordings/'+job.id,{cache:'no-store',signal:AbortSignal.timeout(10000)});
    if (!response.ok) throw Error();
    const {events} = await response.json();
    if (!events?.length || !row.isConnected) return;
    const n = events.filter(e => e.selected === 'panel32').length;
    const preview = node('div','','launch-map');
    const keys = node('div','','legend');
    keys.append(node('span',events.length+' 次内核启动'));
    if (n) keys.append(node('span','专项 '+n+' 次','key panel32'));
    if (n < events.length) keys.append(node('span','原内核 '+(events.length-n)+' 次','key original'));
    preview.append(keys);
    if (events.length <= 10) {
      const strip = node('div','','sequence');
      events.forEach((event,i) => {
        const id = String(i+1).padStart(3,'0');
        const a = node('a',id,event.selected === 'panel32' ? 'panel32' : 'original');
        a.href = '/program?run='+job.id+'#launch-'+(i+1);
        a.title = '第 '+id+' 次启动 · Triton-RISCV → '+(event.selected === 'panel32' ? 'panel32 预编译库' : '原内核')+
          (event.reason === 'shape' ? ' · 专项配置未匹配' : '');
        a.setAttribute('aria-label',a.title);
        strip.append(a);
      });
      preview.append(strip);
    }
    row.querySelector('.job-actions').before(preview);
  } catch {
    if (row.isConnected) row.querySelector('.job-actions').before(node('p','无法预览，请打开结果检查录制文件。','message'));
  }
}

const messages = new Map([
  ['Board script not found or unreadable. Check the path relative to your SSH home.',
    'K3 上找不到脚本或文件不可读。请核对文件的绝对路径或相对 SSH 主目录的路径，并确认有读取权限。'],
  ['Board script timed out. Check its runtime before starting another run.', '脚本超时。请先检查 K3 上的进程状态，再决定是否重新录制。'],
  ['Recording failed. Check SSH, the board runtime and the script on K3.', '录制失败。请检查 SSH、K3 运行环境和脚本路径。'],
  ['SSH connection failed. Check the host alias, network and key access.', 'SSH 连接失败，请检查主机别名、网络和密钥访问权限。'],
  ['SSH unavailable. Check the host alias, SSH client and key access.', 'SSH 不可用，请检查本机 SSH 客户端、主机别名和密钥。'],
  ['Transfer failed. Check SSH and fetch the existing recording ID again.', '下载中断。检查 SSH 连接后重试下载。'],
  ['Transfer or validation failed. Check SSH and available disk space.', '传输或校验失败，请检查 SSH 连接和本机剩余空间。'],
  ['Cannot save or verify recording. Check the recording ID and output directory.', '录制保存或校验失败，请检查本机录制目录和剩余空间。'],
  ['Check local capture folder permissions and free space.', '请检查本机录制目录的写入权限和剩余空间。'],
  ['Diagnostic recovered. No timing runs were started on retry.', '诊断已取回，本次未重新计时。'],
  ['SSH timed out. Check the board job before starting another run.', 'SSH 超时。请先确认 K3 上的脚本是否还在运行。'],
  ['Script or launcher failed. Check the command directly in the board environment.', '脚本或启动程序执行失败，请在 K3 上确认原命令能运行。'],
  ['No complete CPU launch recording. Check script arguments and the Triton CPU backend.', '未采到完整的 CPU 内核启动。请核对脚本参数和 Triton CPU 后端。'],
  ['Block capture requires an updated private K3 recorder.', 'K3 个人录制器不支持分块计时，脚本未执行。请升级个人录制器或关闭分块计时。'],
  ['Worker counters require an updated private K3 recorder.', 'K3 个人录制器不支持工作线程计数，脚本未执行。请升级个人录制器或关闭计数。'],
  ['Diagnostic saved. Timings were not completed. No automatic retries.', '已保留诊断，整进程计时未完成。'],
  ['Recorder stopped. Try downloading the finished capture without running the program again.', '录制器已停止。若板端已录完，可重试下载。'],
  ['A job is already running. Wait for it to finish.', '已有任务运行中，请等待完成。'],
  ['Use a .py path on K3, absolute or relative to the SSH home directory.', '请填 K3 上的 .py 文件路径，使用绝对路径或相对 SSH 主目录的路径。'],
  ['Use at most 32 KiB for script and arguments.', '命令过长，请缩短后重试。'],
  ['CPU runtime or command binding unavailable. Run ruyi-profiler cpu setup first.', 'K3 运行环境尚未就绪，请检查 CPU 后端。']
]);

function jobRow(job) {
  const row = node('article','','job');
  row.dataset.id = job.id;
  row.dataset.status = job.status;
  const head = node('div','','job-head');
  const when = new Date(job.started);
  const heading = node('h3',Number.isNaN(when.getTime()) ? '' : dateFormat.format(when));
  heading.append(node('code',job.id.slice(0,8)));
  heading.title = job.id;
  const state = node('strong',labels[job.status] || job.status);
  head.append(heading,state);
  row.append(head);
  const phase = phases.indexOf(job.status);
  if (phase >= 0) {
    const meter = node('div','','phases');
    phaseLabels.slice(0,job.pairs ? 3 : 2).forEach((label,i) => {
      const item = node('span',label,i<phase ? 'done' : '');
      if (i === phase) item.setAttribute('aria-current','step');
      meter.append(item);
    });
    const elapsed = node('div','','progress-time');
    elapsed.hidden = true;
    elapsed.append(node('span',''),node('time',''));
    row.append(meter,node('p',phaseNotes[phase],'stage-note'),elapsed);
  } else if (job.message && job.status !== 'complete') {
    row.append(node('p',messages.get(job.message) || job.message,'message'));
  }
  const actions = node('div','','job-actions');
  if (job.ready) {
    const link = node('a','打开结果 →','result');
    link.href = '/program?run='+job.id;
    const duration = Number.isFinite(job.elapsed_s) ? (job.download_only ? ' · 重试下载 ' : ' · 用时 ')+clock(job.elapsed_s) : '';
    actions.append(node('span',(job.measured ? '诊断和计时' : '仅诊断')+duration,'content'),link);
  }
  if (job.can_fetch) {
    const recover = node('button','重试下载','recover');
    recover.type = 'button';
    recover.onclick = () => submit({recover:job.id});
    actions.append(node('span','只取回已有文件，不会重跑脚本。','content'),recover);
  } else if (job.status === 'failed' && job.id === focusedId && !job.ready) {
    const edit = node('button','修改命令');
    edit.type = 'button';
    edit.onclick = () => byId('command').focus();
    actions.append(edit);
  }
  if (actions.childElementCount) row.append(actions);
  return row;
}

function render(state) {
  if (!Array.isArray(state.jobs) || !state.jobs.every(job => validId(job.id)) ||
      (state.active !== null && !validId(state.active)) || !state.host) throw Error('Invalid recorder response.');
  active = state.active;
  lastState = state;
  byId('host').textContent = state.host;
  if (active && !focusedId) follow(active);
  const current = state.jobs.find(job => job.id === focusedId);
  // Elapsed time changes on each poll. Keep existing links and keyboard focus intact.
  const signature = focusedId + JSON.stringify(state.jobs, (key,value) =>
    (key==='stage_elapsed_s' || key==='elapsed_s') ? undefined : value);
  if (signature !== previous) {
    const visible = current ? [jobRow(current)] : [];
    const older = state.jobs.filter(job => job !== current);
    if (older.length) {
      const history = node('details','','older');
      history.open = !!byId('jobs').querySelector('.older[open]');
      history.append(node('summary','历史记录（'+older.length+'）'), ...older.map(jobRow));
      visible.push(history);
    }
    byId('jobs').replaceChildren(...visible);
    if (current?.ready) {
      visible[0].classList.add('latest-ready');
      showPreview(visible[0],current);
    }
    previous = signature;
  }
  if (active) showTiming(state.jobs.find(job => job.id === active));
  byId('empty').hidden = !!state.jobs.length || !!active;
  const progress = byId('progress');
  const status = current ? labels[current.status] : '';
  if (byId('announcement').textContent !== status) byId('announcement').textContent = status;
  const message = active && active !== focusedId ? '另一个录制任务正在运行，可在历史记录中查看。' : '';
  if (progress.textContent !== message) progress.textContent = message;
}

async function refresh() {
  clearTimeout(timer);
  const starting = revision;
  try {
    const response = await fetch('/api/k3-jobs',{cache:'no-store',signal:AbortSignal.timeout(10000)});
    if (!response.ok) throw Error('Recorder returned HTTP '+response.status+'.');
    const state = await response.json();
    if (starting !== revision) return;
    render(state);
    if (!connected && byId('command').value && !previewed && !byId('command').hasAttribute('aria-invalid')) validateCommand();
    connected = true;
    byId('recorder-state').textContent = '本机录制器在线';
    byId('recorder-state').dataset.status = 'online';
    byId('connection-error').hidden = true;
  } catch (error) {
    if (starting !== revision) return;
    connected = false;
    byId('recorder-state').textContent = '正在重连本机录制器…';
    byId('recorder-state').dataset.status = 'offline';
    byId('connection-error').textContent = '录制列表刷新失败。请保持本机录制器窗口开启，页面会自动重试。';
    byId('connection-error').hidden = false;
  } finally {
    if (starting === revision) {
      controls();
      timer = setTimeout(refresh,connected && active ? 1200 : 4000);
    }
  }
}

async function submit(payload) {
  if (posting || active || !connected) return;
  // An older poll must not unlock the form after a new job has been accepted.
  revision++;
  clearTimeout(timer);
  posting = true;
  controls();
  byId('error').textContent = '';
  byId('history-error').textContent = '';
  const recovering = !!payload.recover;
  const alert = byId(recovering ? 'history-error' : 'error');
  try {
    const response = await fetch('/api/k3-jobs',{
      method:'POST', headers:{'Content-Type':'application/json','X-Ruyi-Capture':'1'},
      body:JSON.stringify(payload), signal:AbortSignal.timeout(20000)
    });
    const result = await response.json();
    if (response.status !== 202 || !validId(result.id)) {
      alert.textContent = messages.get(result.error) || result.error || '录制器未接受请求。';
      return;
    }
    active = result.id;
    follow(result.id);
    previous = '';
    byId('jobs').replaceChildren();
    byId('empty').hidden = true;
    if (!recovering) {
      byId('confirm').checked = false;
    }
    byId('progress').textContent = recovering ? '正在重试下载…' : '已提交录制请求…';
    if (matchMedia('(max-width:880px)').matches)
      document.querySelector('.history').scrollIntoView({block:'start'});
  } catch {
    alert.textContent = '未收到录制器确认，请先查看录制结果，避免重复提交。';
  } finally {
    posting = false;
    connected = false;
    controls();
    refresh();
  }
}

form.addEventListener('input', event => {
  if (focusedId && !active && !posting && event.target !== byId('confirm')) {
    // A changed command or setting is not the recording currently on screen.
    follow(null);
    if (lastState) render(lastState);
  }
  if (event.target !== byId('confirm')) byId('confirm').checked = false;
  byId('error').textContent = '';
  if (event.target === byId('command')) validateCommand();
  else updatePlan();
  controls();
});
byId('clear-command').onclick = () => {
  byId('command').value = '';
  byId('command').dispatchEvent(new Event('input',{bubbles:true}));
  byId('command').focus();
};
form.onsubmit = event => {
  event.preventDefault();
  if (!byId('submit').disabled) submit(plan());
};
updatePlan();
validateCommand();
refresh();
