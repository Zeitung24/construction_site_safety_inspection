'use strict';
(() => {
  const $ = id => document.getElementById(id), {api, escape:E} = SSP;
  let mode = 'report', photo = null, previewUrl = null, pollGeneration = 0, submitting = false;
  const form = $('submit-form'), description = $('description');
  function removePhoto() {
    photo = null; if (previewUrl) URL.revokeObjectURL(previewUrl); previewUrl = null;
    $('gallery-input').value = ''; $('camera-input').value = '';
    $('preview-image').removeAttribute('src'); $('photo-preview').hidden = true; $('drop-placeholder').hidden = false;
  }
  function setMode(value) {
    mode = value;
    document.querySelectorAll('.mode-tab').forEach(tab => { const selected = tab.dataset.mode === mode; tab.classList.toggle('active', selected); tab.setAttribute('aria-selected', String(selected)); });
    const question = mode === 'question';
    $('photo-area').hidden = question; $('optional-label').hidden = question; $('question-suggestions').hidden = !question;
    $('form-title').textContent = question ? '关于现场安全，直接提问' : '记录您看到的现场';
    $('form-subtitle').textContent = question ? '根据三份知识库规定，给出答复与条款依据。' : '一张照片，让安全问题被及时看见。';
    $('description-label').textContent = question ? '您想了解什么？' : '补充说明';
    $('description-help').textContent = question ? '请尽量描述完整的问题，便于准确查询。' : '仅提交文字时，将作为规范问题为您解答。';
    description.placeholder = question ? '例如：建筑垃圾在现场最多能存放多久？' : '例如：3 号楼东侧，材料堆放占用了通道……';
    description.required = question; description.rows = question ? 7 : 4;
    $('submit-button').querySelector('span').textContent = question ? '查询规范' : '提交反馈';
    SSP.error($('public-error'), '');
    if (question) removePhoto();
  }
  function selectPhoto(file) {
    if (!file) return;
    if (!/\.(jpe?g|png|webp)$/i.test(file.name)) { SSP.error($('public-error'), '请选择 JPG、PNG 或 WebP 照片。'); return; }
    if (file.size > 12 * 1024 * 1024) { SSP.error($('public-error'), '照片不能超过 12 MB。'); return; }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    photo = file; previewUrl = URL.createObjectURL(file); $('preview-image').src = previewUrl;
    $('photo-name').textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB`;
    $('photo-preview').hidden = false; $('drop-placeholder').hidden = true; SSP.error($('public-error'), '');
  }
  function reset(value = mode) {
    pollGeneration++; sessionStorage.removeItem('ssp-active-submission');
    $('submission-content').hidden = false; $('feedback-success').hidden = true; $('question-result').hidden = true;
    description.value = ''; $('character-count').textContent = '0 / 4000'; removePhoto(); setMode(value);
    if (value === 'question') description.focus();
  }
  document.querySelectorAll('.mode-tab').forEach(tab => tab.addEventListener('click', () => setMode(tab.dataset.mode)));
  $('open-camera').addEventListener('click', () => $('camera-input').click());
  $('open-gallery').addEventListener('click', () => $('gallery-input').click());
  ['camera-input','gallery-input'].forEach(id => $(id).addEventListener('change', event => selectPhoto(event.target.files[0])));
  $('dropzone').addEventListener('click', event => { if (!event.target.closest('#remove-photo')) $('gallery-input').click(); });
  $('dropzone').addEventListener('keydown', event => { if (event.target === $('dropzone') && ['Enter',' '].includes(event.key)) { event.preventDefault(); $('gallery-input').click(); } });
  $('remove-photo').addEventListener('click', event => { event.stopPropagation(); removePhoto(); });
  ['dragenter','dragover'].forEach(name => $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.add('dragging'); }));
  ['dragleave','drop'].forEach(name => $('dropzone').addEventListener(name, event => { event.preventDefault(); $('dropzone').classList.remove('dragging'); }));
  $('dropzone').addEventListener('drop', event => { if (event.dataTransfer.files.length > 1) SSP.error($('public-error'), '每次请上传一张照片，每张照片对应一张工单。'); else selectPhoto(event.dataTransfer.files[0]); });
  description.addEventListener('input', () => { $('character-count').textContent = `${description.value.length} / 4000`; });
  document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => { description.value = button.dataset.question; description.dispatchEvent(new Event('input')); description.focus(); }));
  $('report-again').addEventListener('click', () => reset('report')); $('ask-after-report').addEventListener('click', () => reset('question')); $('new-question').addEventListener('click', () => reset('question'));
  function showSubmission(submission) {
    $('submission-content').hidden = true;
    if (submission.kind === 'image') { $('feedback-success').hidden = false; $('receipt-number').textContent = submission.number; return; }
    $('question-result').hidden = false; $('asked-question').textContent = submission.question;
    $('answer-content').hidden = true; $('answer-loading').hidden = false; SSP.error($('answer-error'), '');
    pollAnswer(submission, ++pollGeneration);
  }
  async function pollAnswer(submission, generation) {
    let failures = 0;
    while (generation === pollGeneration) {
      try {
        const result = await api(`/api/submissions/${submission.id}`, {headers:{'X-Submission-Token':submission.access_token}});
        if (generation !== pollGeneration) return;
        failures = 0;
        if (result.status === 'completed') {
          $('answer-loading').hidden = true; $('answer-content').hidden = false;
          $('answer-text').textContent = result.answer.answer;
          $('answer-basis').hidden = !result.answer.basis.length;
          $('answer-basis').innerHTML = result.answer.basis.length ? '<strong>依据条款</strong>' + result.answer.basis.map(b => `<p><strong>${E(b.file)} · ${E(b.clause)}</strong><br>${E(b.evidence)}</p>`).join('') : '';
          return;
        }
        if (result.status === 'failed') { $('answer-loading').hidden = true; SSP.error($('answer-error'), result.error); return; }
        $('answer-progress').textContent = result.status === 'queued' ? '问题已收到，正在排队查询' : '正在查询规定并核对答案';
      } catch (error) {
        failures++;
        if (error.status === 404) { $('answer-loading').hidden = true; SSP.error($('answer-error'), '此咨询记录已不可用，请重新提问。'); return; }
        $('answer-progress').textContent = failures > 2 ? '正在恢复连接，问题已保存' : '正在查询知识库';
      }
      await new Promise(resolve => setTimeout(resolve, document.hidden ? 7000 : 2200));
    }
  }
  form.addEventListener('submit', async event => {
    event.preventDefault(); if (submitting) return;
    const text = description.value.trim();
    if (!photo && !text) { SSP.error($('public-error'), '请上传一张照片，或输入您想咨询的问题。'); return; }
    const body = new FormData(); body.append('description', text); if (photo) body.append('photo', photo);
    submitting = true; $('submit-button').disabled = true; form.setAttribute('aria-busy','true'); SSP.error($('public-error'), '');
    try {
      const submission = await api('/api/submissions', {method:'POST', body});
      submission.question = text;
      try { sessionStorage.setItem('ssp-active-submission', JSON.stringify(submission)); } catch {}
      showSubmission(submission); removePhoto();
    } catch (error) { SSP.error($('public-error'), error.message); }
    finally { submitting = false; $('submit-button').disabled = false; form.removeAttribute('aria-busy'); }
  });
  try { const active = JSON.parse(sessionStorage.getItem('ssp-active-submission')); if (active?.id && active?.access_token) showSubmission(active); } catch {}
})();
