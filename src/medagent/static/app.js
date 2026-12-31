'use strict';

const state = {
  sessionId: '',
  drugs: [],
  stats: null,
  reminders: [],
  suggestions: [],
  sending: false,
  messageSeq: 0,
  notifyTimer: null,
  notifySeen: new Set(),
  modalLastFocus: null,
};

const KIND_META = {
  label_fact: { badge: '说明书事实' },
  ai_summary: { badge: 'AI 辅助摘要' },
  general_reminder: { badge: '通用安全提醒' },
  seek_care: { badge: '需咨询医生或药师' },
  kb_note: { badge: '检索范围说明' },
  interaction_check: { badge: '相互作用校验' },
  interval_guidance: { badge: '服用间隔/注意' },
  refusal: { badge: '已拒绝' },
  emergency: { badge: '紧急提醒' },
  action: { badge: '操作结果' },
  tool_result: { badge: '工具结果' },
  disclaimer: { badge: '重要说明' },
};

const INTENT_LABELS = {
  interaction: '相互作用校验',
  dosage: '用法用量',
  dose_change: '剂量调整请求（已拒绝）',
  population: '特殊人群',
  storage: '贮藏',
  contraindication: '禁忌',
  precautions: '注意事项',
  indication: '适应证',
  general: '说明书检索',
  reminder: '服药提醒',
  multi: '多项说明书问题',
  emergency: '紧急求助',
  unit_conversion: '单位换算',
  unclear: '需要补充信息',
};

const RISK_LABELS = {
  antibiotic: '抗菌药',
  psychotropic: '精神类',
  cardiovascular: '心血管类',
  anticoagulant: '抗凝药',
  antiplatelet: '抗血小板',
  antidiabetic: '糖尿病用药',
  nsaid: 'NSAIDs',
  antihistamine: '抗过敏',
  ppi: '抑酸药',
  diuretic: '利尿剂',
  statin: '他汀类',
  respiratory: '呼吸系统',
  hormone: '激素类',
  topical: '外用制剂',
  gi: '消化系统',
  tcm: '中成药',
};

const SECTION_ORDER = [
  ['composition', '成份'],
  ['indication', '适应症'],
  ['dosage', '用法用量'],
  ['adverse_reactions', '不良反应'],
  ['contraindications', '禁忌'],
  ['precautions', '注意事项'],
  ['interactions', '药物相互作用'],
  ['overdose', '药物过量'],
  ['storage', '贮藏'],
];

function byId(id) {
  return document.getElementById(id);
}

function createEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

function clearElement(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function setHidden(node, hidden) {
  if (!node) {
    return;
  }
  if (hidden) {
    node.setAttribute('hidden', '');
  } else {
    node.removeAttribute('hidden');
  }
}

function storageGet(storage, key) {
  try {
    return storage.getItem(key);
  } catch (error) {
    return null;
  }
}

function storageSet(storage, key, value) {
  try {
    storage.setItem(key, value);
  } catch (error) {
    // Storage may be unavailable in private mode; the session still works.
  }
}

let toastTimer = null;
function showToast(message, duration = 3200) {
  const toast = byId('toast');
  if (!toast) {
    return;
  }
  if (toastTimer) {
    clearTimeout(toastTimer);
  }
  toast.textContent = message;
  setHidden(toast, false);
  toast.classList.remove('show');
  void toast.offsetWidth;
  toast.classList.add('show');
  toastTimer = setTimeout(() => {
    toast.classList.remove('show');
    setHidden(toast, true);
  }, duration);
}

function safeUrl(raw) {
  if (!raw) {
    return '';
  }
  try {
    const parsed = new URL(raw, window.location.origin);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
  } catch (error) {
    return '';
  }
  return '';
}

function makeSessionId() {
  if (window.crypto && typeof window.crypto.randomUUID === 'function') {
    return window.crypto.randomUUID().replace(/-/g, '');
  }
  const bytes = new Uint8Array(16);
  if (window.crypto && typeof window.crypto.getRandomValues === 'function') {
    window.crypto.getRandomValues(bytes);
  } else {
    for (let index = 0; index < bytes.length; index += 1) {
      bytes[index] = Math.floor(Math.random() * 256);
    }
  }
  return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('');
}

function loadSessionId() {
  const saved = storageGet(window.localStorage, 'medagent_session_id');
  if (saved && /^[A-Za-z0-9_-]{8,80}$/.test(saved)) {
    return saved;
  }
  const fresh = makeSessionId();
  storageSet(window.localStorage, 'medagent_session_id', fresh);
  return fresh;
}

async function api(path, options = {}) {
  const method = options.method || 'GET';
  const headers = { Accept: 'application/json' };
  const init = { method, headers };
  if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(options.body);
  }
  let response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    throw new Error('无法连接服务，请确认服务已启动后重试。');
  }
  let data = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }
  } else {
    try {
      await response.text();
    } catch (error) {
      // Ignore body read failures on error responses.
    }
  }
  if (!response.ok) {
    const message = data && data.error ? data.error : `请求失败（${response.status}）`;
    throw new Error(message);
  }
  return data;
}

/* ------------------------------------------------------------------ bootstrap */
async function loadBootstrap() {
  try {
    const [stats, drugsPayload, remindersPayload] = await Promise.all([
      api('/api/stats'),
      api('/api/drugs'),
      api('/api/reminders'),
    ]);
    state.stats = stats;
    state.drugs = Array.isArray(drugsPayload.drugs) ? drugsPayload.drugs : [];
    state.reminders = Array.isArray(remindersPayload.reminders) ? remindersPayload.reminders : [];
    populateReminderDrugs();
    renderStats();
    renderDrugs();
    renderReminders();
    if (stats.labels_built_at) {
      const built = String(stats.labels_built_at).slice(0, 10);
      byId('footer-meta').textContent = `说明书构建 ${built} · 仅供检索演示 · 不构成医疗建议`;
    }
    if ('Notification' in window && Notification.permission === 'granted') {
      startNotificationPolling();
    }
  } catch (error) {
    const badge = byId('vector-badge');
    badge.textContent = '服务连接失败';
    badge.classList.remove('pill-light');
    badge.classList.add('pill-dark');
    appendSystemError(`知识库加载失败：${error.message}`);
    setHidden(byId('welcome'), true);
  }
}

function populateReminderDrugs() {
  const select = byId('reminder-drug');
  clearElement(select);
  for (const drug of state.drugs) {
    const option = document.createElement('option');
    option.value = drug.drug_id;
    option.textContent = drug.trade_name
      ? `${drug.generic_name}（${drug.trade_name}）`
      : drug.generic_name;
    select.appendChild(option);
  }
}

function renderStats() {
  const container = byId('kb-stats');
  clearElement(container);
  const stats = state.stats;
  if (!stats) {
    container.appendChild(createEl('p', 'hint', '暂无知识库状态。'));
    return;
  }
  const badge = byId('vector-badge');
  const isQdrant = stats.vector_backend === 'qdrant';
  badge.textContent = isQdrant ? '检索：Qdrant + BM25' : '检索：本地向量 + BM25';
  badge.classList.remove('pill-light', 'pill-dark');
  badge.classList.add('pill', 'pill-dark');
  if (stats.qdrant_error) {
    badge.title = stats.qdrant_error;
  }

  const ruleCount = stats.interactions && typeof stats.interactions.rule_count === 'number'
    ? stats.interactions.rule_count
    : 0;
  const cards = [
    { value: stats.label_count, label: '已收录说明书（份）' },
    { value: stats.chunk_count, label: '说明书切块（条）' },
    { value: ruleCount, label: '人工核对规则（条）' },
    { value: isQdrant ? 'Qdrant' : '本地', label: '向量检索后端' },
  ];
  for (const card of cards) {
    const item = createEl('div', 'stat-card');
    item.appendChild(createEl('span', 'stat-value', card.value));
    item.appendChild(createEl('span', 'stat-label', card.label));
    container.appendChild(item);
  }
  const tools = Array.isArray(stats.tools) ? stats.tools.map((tool) => tool.name) : [];
  const embeddingLabel = stats.embedding_provider === 'openai-compatible'
    ? `嵌入 ${stats.embedding_model || ''}`.trim()
    : '本地 hashing';
  const chatLabel = stats.chat_model && stats.chat_model.enabled
    ? `对话模型 ${stats.chat_model.model || ''}（意图/参数/受控摘要）`
    : '规则意图';
  const caption = createEl(
    'p',
    'stat-caption',
    `工具：${tools.join(' · ')}\n嵌入：${embeddingLabel}（${stats.embedding_dim} 维）· ${chatLabel} · 规则表：${(stats.interactions && stats.interactions.title) || '未加载'}`,
  );
  container.appendChild(caption);
}

function renderRiskTagRow(tags, maxTags = 3) {
  const row = createEl('div', 'tag-row');
  const mapped = (Array.isArray(tags) ? tags : []).filter((tag) => RISK_LABELS[tag]).slice(0, maxTags);
  for (const tag of mapped) {
    row.appendChild(createEl('span', `tag tag-risk-${tag}`, RISK_LABELS[tag]));
  }
  return row;
}

function renderDrugs() {
  const container = byId('drug-list');
  const count = byId('drug-count');
  const query = (byId('drug-filter').value || '').trim().toLowerCase();
  clearElement(container);
  count.textContent = String(state.drugs.length);
  const filtered = state.drugs.filter((drug) => {
    if (!query) {
      return true;
    }
    const haystack = [
      drug.generic_name,
      drug.trade_name,
      drug.ingredient,
      ...(Array.isArray(drug.aliases)
        ? drug.aliases.map((alias) => (typeof alias === 'string' ? alias : alias.text || ''))
        : []),
      drug.manufacturer,
      drug.approval_number,
      drug.specification,
    ]
      .filter(Boolean)
      .join(' ')
      .toLowerCase();
    return haystack.includes(query);
  });
  if (!filtered.length) {
    container.appendChild(createEl('p', 'empty-state', '没有匹配的已收录药品。'));
    return;
  }
  for (const drug of filtered) {
    const button = createEl('button', 'drug-item');
    button.type = 'button';
    button.dataset.drugId = drug.drug_id;
    button.appendChild(createEl('span', 'drug-name', drug.generic_name));
    const version = drug.version_date || '版本未标注';
    button.appendChild(createEl('span', 'drug-sub', `${drug.manufacturer || '未标注厂家'} · ${version}`));
    if (Array.isArray(drug.risk_tags) && drug.risk_tags.length) {
      button.appendChild(renderRiskTagRow(drug.risk_tags));
    }
    container.appendChild(button);
  }
}

/* ------------------------------------------------------------------ label detail modal */
const HIGH_RISK_TAGS = ['antibiotic', 'psychotropic', 'cardiovascular'];

function shortDate(value) {
  if (!value) {
    return '未标注';
  }
  return String(value).slice(0, 10);
}

function addMetaItem(parent, label, value) {
  const item = createEl('div', 'meta-item');
  item.appendChild(createEl('span', 'meta-label', `${label}：`));
  item.appendChild(createEl('span', 'meta-value', value || '未标注'));
  parent.appendChild(item);
}

async function openDrugModal(drugId) {
  try {
    const detail = await api(`/api/drugs/${encodeURIComponent(drugId)}`);
    renderDrugModal(detail);
    state.modalLastFocus = document.activeElement;
    setHidden(byId('drug-modal'), false);
    document.body.classList.add('modal-open');
    byId('modal-close').focus();
  } catch (error) {
    showToast(`无法打开说明书详情：${error.message}`);
  }
}

function renderDrugModal(detail) {
  byId('modal-title').textContent = detail.generic_name || '药品说明书';
  const subtitleParts = [];
  if (detail.trade_name) {
    subtitleParts.push(`商品名：${detail.trade_name}`);
  }
  subtitleParts.push(detail.manufacturer || '厂家未标注');
  if (detail.specification) {
    subtitleParts.push(`规格：${detail.specification}`);
  }
  byId('modal-subtitle').textContent = subtitleParts.join(' · ');

  const body = byId('modal-body');
  clearElement(body);

  const meta = createEl('div', 'modal-meta-grid');
  addMetaItem(meta, '通用名称', detail.generic_name);
  addMetaItem(meta, '批准文号', detail.approval_number);
  addMetaItem(meta, '版本日期', shortDate(detail.version && detail.version.effective_version_date));
  addMetaItem(meta, '规格', detail.specification);
  addMetaItem(meta, '上市许可持有人', detail.marketing_authorization_holder || detail.manufacturer);
  addMetaItem(meta, '生产企业', detail.manufacturer);
  addMetaItem(meta, '来源', (detail.source && detail.source.name) || '未标注');
  addMetaItem(meta, '采集时间', shortDate(detail.source && detail.source.retrieved_at));
  body.appendChild(meta);

  const tags = Array.isArray(detail.risk_tags) ? detail.risk_tags : [];
  const highRisk = tags.filter((tag) => HIGH_RISK_TAGS.includes(tag));
  if (highRisk.length) {
    body.appendChild(
      createEl(
        'p',
        'modal-risk-note',
        `项目规则标记：${highRisk.map((tag) => RISK_LABELS[tag] || tag).join('、')}。涉及这类药品的适用、疗程和剂量调整，请咨询医生或药师；本工具不提供处方或剂量加减建议。`,
      ),
    );
  } else if (tags.length) {
    const row = renderRiskTagRow(tags, 6);
    const wrapper = createEl('div', 'modal-block');
    wrapper.appendChild(row);
    body.appendChild(wrapper);
  }

  const sourceUrl = safeUrl(detail.source && (detail.source.page_url || detail.source.url));
  if (sourceUrl) {
    const link = createEl('a', 'modal-source-link', '打开数据来源页 ↗');
    link.href = sourceUrl;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    body.appendChild(link);
  }

  const sections = detail.sections || {};
  const opened = new Set(['indication', 'dosage']);
  for (const [key, heading] of SECTION_ORDER) {
    const text = sections[key];
    if (!text) {
      continue;
    }
    const details = createEl('details', 'modal-section');
    details.open = opened.has(key);
    details.appendChild(createEl('summary', '', heading));
    details.appendChild(createEl('div', 'modal-section-body', text));
    body.appendChild(details);
  }

  const populations = Array.isArray(detail.special_populations) ? detail.special_populations : [];
  for (const row of populations) {
    if (!row || !row.text) {
      continue;
    }
    const details = createEl('details', 'modal-section');
    details.appendChild(createEl('summary', '', row.heading || '特殊人群用药'));
    details.appendChild(createEl('div', 'modal-section-body', row.text));
    body.appendChild(details);
  }
  if (!body.querySelector('.modal-section')) {
    body.appendChild(createEl('p', 'modal-empty', '该药品当前没有可展示的结构化章节。'));
  }

  const verification = detail.verification || {};
  const noteText = `${(verification.notes || []).join(' ')} 同名不同厂家、不同剂型或规格的说明书不可混用。`;
  body.appendChild(createEl('p', 'modal-footnote', noteText));
}

function closeDrugModal() {
  const modal = byId('drug-modal');
  if (modal.hidden) {
    return;
  }
  setHidden(modal, true);
  document.body.classList.remove('modal-open');
  if (state.modalLastFocus && typeof state.modalLastFocus.focus === 'function') {
    state.modalLastFocus.focus();
  }
  state.modalLastFocus = null;
}

/* ------------------------------------------------------------------ chat rendering */
function scrollChatToBottom() {
  const box = byId('chat-scroll');
  box.scrollTop = box.scrollHeight;
}

function scrollChildToTop(child, offset = 12) {
  const box = byId('chat-scroll');
  if (!box || !child) {
    return;
  }
  const boxRect = box.getBoundingClientRect();
  const childRect = child.getBoundingClientRect();
  box.scrollTop += childRect.top - boxRect.top - offset;
}

function hideWelcome() {
  setHidden(byId('welcome'), true);
}

function appendUserMessage(text) {
  const message = createEl('div', 'message user');
  message.appendChild(createEl('div', 'user-bubble', text));
  byId('messages').appendChild(message);
  scrollChatToBottom();
}

function appendSystemError(text) {
  const wrapper = createEl('div', 'message system-error');
  wrapper.appendChild(createEl('div', 'system-error-box', text));
  byId('messages').appendChild(wrapper);
  scrollChatToBottom();
}

function appendTyping() {
  const message = createEl('div', 'message assistant');
  message.appendChild(createEl('div', 'message-avatar', 'AI'));
  const main = createEl('div', 'message-main');
  main.appendChild(createEl('div', 'message-role', '说明书助手'));
  const box = createEl('div', 'typing-box');
  box.appendChild(createEl('span', '', '正在检索说明书、核对相互作用并检查安全护栏'));
  const dots = createEl('span', 'typing-dots');
  for (let index = 0; index < 3; index += 1) {
    dots.appendChild(createEl('span'));
  }
  box.appendChild(dots);
  main.appendChild(box);
  message.appendChild(main);
  byId('messages').appendChild(message);
  scrollChatToBottom();
  return message;
}

function focusCitation(origin, citationId) {
  const message = origin.closest('.message');
  if (!message) {
    return;
  }
  const card = Array.from(message.querySelectorAll('.cite-card')).find(
    (item) => item.dataset.citeId === citationId,
  );
  if (!card) {
    return;
  }
  const details = card.closest('details');
  if (details) {
    details.open = true;
  }
  card.classList.add('cite-highlight');
  setTimeout(() => card.classList.remove('cite-highlight'), 2400);
  window.requestAnimationFrame(() => {
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
}

function createCitationChip(citationId) {
  const button = createEl('button', 'citation-chip', citationId);
  button.type = 'button';
  button.title = `查看出处 ${citationId}`;
  button.dataset.citeId = citationId;
  button.addEventListener('click', () => focusCitation(button, citationId));
  return button;
}

function renderBlock(block) {
  const kind = block.kind || 'general_reminder';
  const meta = KIND_META[kind] || { badge: '信息' };
  if (kind === 'disclaimer') {
    const row = createEl('div', 'block block-disclaimer');
    row.appendChild(createEl('span', 'badge', meta.badge));
    row.appendChild(createEl('p', 'block-text', block.text || ''));
    return row;
  }
  const tone = kind === 'interaction_check' ? ` sev-${block.severity || 'info'}` : '';
  const card = createEl('article', `block block-${kind}${tone}`);
  const head = createEl('div', 'block-head');
  head.appendChild(createEl('span', 'badge', meta.badge));
  if (block.title && block.title !== meta.badge) {
    head.appendChild(createEl('h4', 'block-title', block.title));
  }
  card.appendChild(head);
  card.appendChild(createEl('p', 'block-text', block.text || ''));
  if (Array.isArray(block.citation_ids) && block.citation_ids.length) {
    const chips = createEl('div', 'citation-chips');
    for (const citationId of block.citation_ids) {
      chips.appendChild(createCitationChip(citationId));
    }
    card.appendChild(chips);
  }
  return card;
}

function renderCitations(answer) {
  const citations = Array.isArray(answer.citations) ? answer.citations : [];
  if (!citations.length) {
    return null;
  }
  const details = createEl('details', 'sources');
  details.open = true;
  const summary = createEl('summary', '', '说明书出处');
  summary.appendChild(createEl('span', '', `（${citations.length} 条，均可回到具体说明书章节）`));
  details.appendChild(summary);
  const list = createEl('div', 'cite-list');
  for (const citation of citations) {
    const card = createEl('article', 'cite-card');
    card.dataset.citeId = citation.id || '';
    const head = createEl('div', 'cite-head');
    head.appendChild(createEl('span', 'cite-id', citation.id || '—'));
    head.appendChild(
      createEl(
        'span',
        '',
        `${citation.generic_name || ''}${citation.trade_name ? `（${citation.trade_name}）` : ''}`,
      ),
    );
    head.appendChild(createEl('span', 'cite-section', citation.section_label || '说明书章节'));
    card.appendChild(head);
    card.appendChild(createEl('div', 'cite-quote', citation.quote || ''));
    const meta = createEl('div', 'cite-meta');
    addMetaItem(meta, '厂家', citation.manufacturer);
    addMetaItem(meta, '批准文号', citation.approval_number);
    addMetaItem(meta, '版本日期', shortDate(citation.version_date));
    addMetaItem(meta, '规格', citation.specification);
    addMetaItem(meta, '来源', citation.source_name);
    addMetaItem(meta, '采集时间', shortDate(citation.retrieved_at));
    card.appendChild(meta);
    const sourceUrl = safeUrl(citation.source_url);
    if (sourceUrl) {
      const link = createEl('a', 'source-link', '打开来源页 ↗');
      link.href = sourceUrl;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      card.appendChild(link);
    }
    list.appendChild(card);
  }
  details.appendChild(list);
  return details;
}

function renderTrace(trace) {
  if (!Array.isArray(trace) || !trace.length) {
    return null;
  }
  const details = createEl('details', 'trace');
  details.appendChild(createEl('summary', '', `执行过程（${trace.length} 步）`));
  const list = createEl('ol', 'trace-list');
  for (const step of trace) {
    const item = createEl('li', 'trace-item');
    item.appendChild(createEl('span', 'trace-step', String(step.step || '')));
    item.appendChild(createEl('span', 'trace-tool', step.tool || ''));
    const status = step.status || 'ok';
    item.appendChild(createEl('span', `trace-status status-${status}`, status));
    item.appendChild(createEl('span', 'trace-summary', step.summary || ''));
    list.appendChild(item);
  }
  details.appendChild(list);
  return details;
}

function appendAssistantMessage(response) {
  state.messageSeq += 1;
  const answer = response.answer || {};
  const message = createEl('div', 'message assistant');
  message.appendChild(createEl('div', 'message-avatar', 'AI'));
  const main = createEl('div', 'message-main');

  const role = createEl('div', 'message-role');
  role.appendChild(createEl('span', '', '说明书助手'));
  if (INTENT_LABELS[response.intent]) {
    role.appendChild(createEl('span', 'intent-chip', INTENT_LABELS[response.intent]));
  }
  main.appendChild(role);

  if (answer.headline) {
    main.appendChild(createEl('h3', 'answer-headline', answer.headline));
  }
  const blocksBox = createEl('div', 'blocks');
  for (const block of Array.isArray(answer.blocks) ? answer.blocks : []) {
    blocksBox.appendChild(renderBlock(block));
  }
  main.appendChild(blocksBox);

  const citations = renderCitations(answer);
  if (citations) {
    main.appendChild(citations);
  }
  const trace = renderTrace(response.trace);
  if (trace) {
    main.appendChild(trace);
  }

  message.appendChild(main);
  byId('messages').appendChild(message);
  // Long, card-based answers should be read from the headline down, not from
  // whichever citation happens to be at the bottom.
  scrollChildToTop(message);
}

function renderQuickPrompts(suggestions) {
  const box = byId('quick-prompts');
  clearElement(box);
  const items = Array.isArray(suggestions) ? suggestions.filter(Boolean) : [];
  if (!items.length || state.sending) {
    setHidden(box, true);
    return;
  }
  for (const suggestion of items) {
    const button = createEl('button', 'prompt-chip', suggestion);
    button.type = 'button';
    button.addEventListener('click', () => sendMessage(suggestion));
    box.appendChild(button);
  }
  setHidden(box, false);
}

function updateSendState() {
  const button = byId('send-button');
  button.disabled = state.sending;
  button.textContent = state.sending ? '检索中…' : '发送';
  byId('message-input').setAttribute('aria-busy', state.sending ? 'true' : 'false');
}

async function sendMessage(rawText) {
  const text = (rawText || '').trim();
  if (!text) {
    showToast('请输入你的问题。');
    return;
  }
  if (state.sending) {
    showToast('上一条消息还在处理中，请稍候。');
    return;
  }
  state.sending = true;
  state.suggestions = [];
  updateSendState();
  hideWelcome();
  appendUserMessage(text);
  const input = byId('message-input');
  input.value = '';
  renderQuickPrompts([]);
  const typing = appendTyping();
  try {
    const response = await api('/api/chat', {
      method: 'POST',
      body: { message: text, session_id: state.sessionId },
    });
    typing.remove();
    if (response.session_id) {
      state.sessionId = response.session_id;
      storageSet(window.localStorage, 'medagent_session_id', state.sessionId);
    }
    appendAssistantMessage(response);
    const suggestions = response.answer && Array.isArray(response.answer.suggestions)
      ? response.answer.suggestions
      : [];
    state.suggestions = suggestions;
    renderQuickPrompts(suggestions);
  } catch (error) {
    typing.remove();
    appendSystemError(`请求没有完成：${error.message}`);
  } finally {
    state.sending = false;
    updateSendState();
    input.focus();
  }
}

function resetChat() {
  if (state.sending) {
    showToast('当前消息还在处理中，请稍候再开始新对话。');
    return;
  }
  state.sessionId = makeSessionId();
  storageSet(window.localStorage, 'medagent_session_id', state.sessionId);
  state.suggestions = [];
  clearElement(byId('messages'));
  renderQuickPrompts([]);
  setHidden(byId('welcome'), false);
  byId('message-input').value = '';
  byId('chat-scroll').scrollTop = 0;
  byId('message-input').focus();
  showToast('已开始新对话。');
}

/* ------------------------------------------------------------------ reminders UI */
function setReminderMessage(text, isError = false) {
  const node = byId('reminder-msg');
  node.textContent = text || '';
  node.classList.toggle('error', Boolean(isError));
}

function loadSeenOccurrences() {
  const raw = storageGet(window.sessionStorage, 'medagent_notify_seen');
  if (!raw) {
    return new Set();
  }
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return new Set(parsed.map(String));
    }
  } catch (error) {
    return new Set();
  }
  return new Set();
}

function persistSeenOccurrences() {
  try {
    storageSet(
      window.sessionStorage,
      'medagent_notify_seen',
      JSON.stringify(Array.from(state.notifySeen).slice(-200)),
    );
  } catch (error) {
    // Ignore storage quota errors; notifications still work for this page.
  }
}

function renderReminders() {
  const container = byId('reminder-list');
  clearElement(container);
  if (!state.reminders.length) {
    container.appendChild(createEl('p', 'empty-state', '还没有提醒。选择药品并输入具体时间后添加。'));
    return;
  }
  for (const reminder of state.reminders) {
    const item = createEl('article', 'reminder-item');
    const top = createEl('div', 'reminder-top');
    top.appendChild(createEl('h4', 'reminder-name', reminder.generic_name));
    const deleteButton = createEl('button', 'delete-button', '删除');
    deleteButton.type = 'button';
    deleteButton.dataset.reminderId = String(reminder.id);
    top.appendChild(deleteButton);
    item.appendChild(top);
    const times = createEl('div', 'reminder-times');
    for (const time of reminder.times || []) {
      times.appendChild(createEl('span', 'reminder-time', time));
    }
    item.appendChild(times);
    const end = reminder.end_date || '长期';
    let meta = `${reminder.start_date} 至 ${end}`;
    if (reminder.note) {
      meta += ` · ${reminder.note}`;
    }
    item.appendChild(createEl('p', 'reminder-meta', meta));
    container.appendChild(item);
  }
}

async function loadReminders() {
  const payload = await api('/api/reminders');
  state.reminders = Array.isArray(payload.reminders) ? payload.reminders : [];
  renderReminders();
}

async function handleReminderSubmit(event) {
  event.preventDefault();
  const drugId = byId('reminder-drug').value;
  const rawTimes = byId('reminder-times').value.trim();
  const note = byId('reminder-note').value.trim();
  if (!drugId) {
    setReminderMessage('请先选择一种已收录药品。', true);
    return;
  }
  if (!rawTimes) {
    setReminderMessage('请输入提醒时间，例如 08:00, 20:00。', true);
    return;
  }
  const times = rawTimes.split(/[,，、;；\s]+/).map((part) => part.trim()).filter(Boolean);
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  button.textContent = '添加中…';
  try {
    const payload = await api('/api/reminders', {
      method: 'POST',
      body: { drug_id: drugId, times, note },
    });
    const created = payload.reminder;
    setReminderMessage(`已添加：${created.generic_name}，每天 ${created.times.join('、')}。`);
    byId('reminder-times').value = '';
    byId('reminder-note').value = '';
    await loadReminders();
    if ('Notification' in window && Notification.permission === 'granted') {
      startNotificationPolling();
    }
  } catch (error) {
    setReminderMessage(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = '添加提醒';
  }
}

async function deleteReminder(reminderId) {
  if (!window.confirm('删除这条服药提醒？')) {
    return;
  }
  try {
    await api(`/api/reminders/${reminderId}`, { method: 'DELETE' });
    setReminderMessage('提醒已删除。');
    await loadReminders();
  } catch (error) {
    setReminderMessage(error.message, true);
  }
}

async function pollDueReminders() {
  if (!('Notification' in window) || Notification.permission !== 'granted') {
    return;
  }
  try {
    const payload = await api('/api/reminders/due?window_minutes=2');
    for (const occurrence of payload.due || []) {
      const key = occurrence.occurrence_key || `${occurrence.reminder_id}:${occurrence.time}`;
      if (state.notifySeen.has(key)) {
        continue;
      }
      state.notifySeen.add(key);
      const title = `服药提醒：${occurrence.generic_name}`;
      const body = `${occurrence.time}${occurrence.note ? ` · ${occurrence.note}` : ''}；请按医嘱或说明书用药。`;
      try {
        new Notification(title, { body, tag: key });
      } catch (error) {
        // Some browsers only allow notifications from a service worker.
      }
      showToast(`${title}（${occurrence.time}）`);
    }
    persistSeenOccurrences();
  } catch (error) {
    // Polling errors should not interrupt the chat.
  }
}

function startNotificationPolling() {
  if (state.notifyTimer) {
    clearInterval(state.notifyTimer);
  }
  pollDueReminders();
  state.notifyTimer = window.setInterval(pollDueReminders, 30000);
}

async function enableBrowserNotifications() {
  if (!('Notification' in window)) {
    setReminderMessage('当前浏览器不支持系统通知；可以继续使用页面内的服药提醒。', true);
    return;
  }
  let permission = Notification.permission;
  if (permission === 'default') {
    try {
      permission = await Notification.requestPermission();
    } catch (error) {
      permission = 'denied';
    }
  }
  if (permission !== 'granted') {
    setReminderMessage('浏览器通知未授权。你仍可在本页查看提醒；如需系统通知，请在浏览器设置中允许通知。', true);
    return;
  }
  setReminderMessage('浏览器提醒已开启：页面保持打开时，到点会弹出通知。');
  startNotificationPolling();
}

/* ------------------------------------------------------------------ conversion UI */
async function handleConvertSubmit(event) {
  event.preventDefault();
  const value = byId('convert-value').value.trim();
  const fromUnit = byId('convert-from').value;
  const toUnit = byId('convert-to').value;
  const resultNode = byId('convert-result');
  if (!value) {
    resultNode.textContent = '请输入要换算的数值。';
    resultNode.classList.add('error');
    return;
  }
  try {
    const result = await api('/api/tools/convert', {
      method: 'POST',
      body: { value, from_unit: fromUnit, to_unit: toUnit },
    });
    resultNode.textContent = `${result.display}\n${result.disclaimer}`;
    resultNode.classList.remove('error');
  } catch (error) {
    resultNode.textContent = error.message;
    resultNode.classList.add('error');
  }
}

/* ------------------------------------------------------------------ events */
function bindEvents() {
  const form = byId('chat-form');
  const input = byId('message-input');
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    sendMessage(input.value);
  });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      event.preventDefault();
      sendMessage(input.value);
    }
  });
  byId('btn-new-chat').addEventListener('click', resetChat);
  for (const button of document.querySelectorAll('.demo-step')) {
    button.addEventListener('click', () => sendMessage(button.dataset.demoText || ''));
  }
  byId('drug-filter').addEventListener('input', renderDrugs);
  byId('drug-list').addEventListener('click', (event) => {
    const item = event.target.closest('.drug-item');
    if (item && item.dataset.drugId) {
      openDrugModal(item.dataset.drugId);
    }
  });
  byId('modal-close').addEventListener('click', closeDrugModal);
  byId('drug-modal').addEventListener('click', (event) => {
    if (event.target === byId('drug-modal')) {
      closeDrugModal();
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !byId('drug-modal').hidden) {
      closeDrugModal();
    }
  });
  byId('reminder-form').addEventListener('submit', handleReminderSubmit);
  byId('reminder-list').addEventListener('click', (event) => {
    const button = event.target.closest('.delete-button');
    if (button && button.dataset.reminderId) {
      deleteReminder(Number(button.dataset.reminderId));
    }
  });
  byId('notify-button').addEventListener('click', enableBrowserNotifications);
  byId('convert-form').addEventListener('submit', handleConvertSubmit);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && 'Notification' in window && Notification.permission === 'granted') {
      pollDueReminders();
    }
  });
}

function init() {
  state.sessionId = loadSessionId();
  state.notifySeen = loadSeenOccurrences();
  updateSendState();
  bindEvents();
  loadBootstrap();
}

document.addEventListener('DOMContentLoaded', init);
