'use strict';
(() => {
  const $ = id => document.getElementById(id), {api,escape:E} = SSP, state = $('detail-state');
  if (!state) return;
  const recordId = state.dataset.recordId, orderId = Number(state.dataset.orderId);
  let order, catalog = [], zone, saving = false, annotationTimer, photoMode = 'annotated';
  let originalPhoto, previewOverview = null, previewGeneration = 0, draftGeometryChanged = false;
  const useDraftImages = () => !!window.sspOrderDirty && draftGeometryChanged;
  const hasSingleBox = h => h.annotation_status === 'located' && Array.isArray(h.bounding_boxes) && h.bounding_boxes.length === 1;
  const annotationBusy = () => ['queued','processing'].includes(order?.annotation_status);
  const xIcon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg>';
  const timeLabel = value => SSP.formatTime(value, zone);
  const inputValue = value => { if (!value) return ''; const date = new Date(value); return new Date(date.getTime() - date.getTimezoneOffset()*60000).toISOString().slice(0,16); };
  function markDirty(event) {
    window.sspOrderDirty = true; $('save-status').textContent = '有未保存的修改'; $('save-status').classList.add('dirty');
    if (['location','evidence'].includes(event?.target?.dataset.field)) {
      const figure = event.target.closest('.hazard-card').querySelector('.hazard-annotation');
      if (figure) { figure.className = 'annotation-placeholder'; figure.textContent = '隐患说明已修改，保存后请重新标注位置。'; }
      const index = Number(event.target.closest('.hazard-card').dataset.index);
      Object.assign(order.hazards[index], {bounding_boxes:[],annotated_image:null,annotation_status:'stale'});
      draftGeometryChanged = true;
      previewOverview = null; updateSourcePhoto(); drawDraftAnnotations();
    }
  }
  function updateSourcePhoto() {
    const draft = useDraftImages();
    const hasAnnotation = draft ? !!previewOverview : !!order?.annotated_image;
    if (!$('source-image')) return;
    $('show-annotated-photo').hidden = !hasAnnotation;
    const annotated = hasAnnotation && photoMode === 'annotated';
    $('source-image').src = annotated && draft ? previewOverview : `/api/officer/records/${recordId}/${annotated ? 'annotated-image' : 'image'}${annotated ? '?v='+encodeURIComponent(order.annotated_image) : ''}`;
    $('source-image').alt = annotated ? '最终隐患的红框总览' : '用户提交的施工现场原图';
    $('zoomed-image').src = $('source-image').src;
    $('show-original-photo').classList.toggle('active',!annotated);
    $('show-annotated-photo').classList.toggle('active',annotated);
  }
  async function drawDraftAnnotations() {
    const generation = ++previewGeneration;
    if (!useDraftImages()) return;
    const selected = order.hazards.map((h,i)=>({h,i})).filter(({h})=>hasSingleBox(h));
    previewOverview = null;
    updateSourcePhoto();
    if (!selected.length) return;
    try {
      if (!originalPhoto) originalPhoto = new Promise((resolve,reject)=>{
        const image = new Image(); image.onload=()=>resolve(image); image.onerror=()=>reject(new Error('原图暂不可用'));
        image.src=`/api/officer/records/${recordId}/image`;
      });
      const image = await originalPhoto;
      if (generation!==previewGeneration || !useDraftImages()) return;
      const scale = Math.min(1,1400/Math.max(image.naturalWidth,image.naturalHeight));
      function draw(items) {
        const canvas=document.createElement('canvas'); canvas.width=Math.round(image.naturalWidth*scale); canvas.height=Math.round(image.naturalHeight*scale);
        const context=canvas.getContext('2d'); context.drawImage(image,0,0,canvas.width,canvas.height);
        const stroke=Math.max(2,Math.round(Math.min(canvas.width,canvas.height)/160)),font=Math.max(13,Math.min(30,Math.round(Math.min(canvas.width,canvas.height)/40)));
        context.lineWidth=stroke; context.font=`${font}px sans-serif`; context.textBaseline='top';
        for(const {h,i} of items) {
          const [left,top,right,bottom]=h.bounding_boxes[0];
          const x=Math.round(left*(canvas.width-1)/1000),y=Math.round(top*(canvas.height-1)/1000),x2=Math.round(right*(canvas.width-1)/1000),y2=Math.round(bottom*(canvas.height-1)/1000);
          context.strokeStyle='#e62323';context.strokeRect(x+stroke/2,y+stroke/2,Math.max(1,x2-x-stroke),Math.max(1,y2-y-stroke));
          const label=`${i+1}.${h.code}`,width=context.measureText(label).width+8,height=font+6;
          const labelX=Math.max(0,Math.min(x,canvas.width-width)),labelY=y>=height?y-height:Math.max(0,Math.min(y2+stroke,canvas.height-height));
          context.fillStyle='#e62323';context.fillRect(labelX,labelY,width,height);context.fillStyle='white';context.fillText(label,labelX+4,labelY+3);
        }
        return canvas.toDataURL('image/png');
      }
      previewOverview=draw(selected);
      for(const item of selected) {
        const picture=document.querySelector(`.hazard-card[data-index="${item.i}"] .hazard-annotation img`);
        if(picture) { const source=draw([item]);picture.src=source;picture.closest('a').href=source; }
      }
      updateSourcePhoto();
    } catch { originalPhoto=null; }
  }
  function readForm() {
    const hazards = [...document.querySelectorAll('.hazard-card')].map((card,index) => ({
      ...order.hazards[index], code:card.querySelector('[data-field="code"]').value,
      location:card.querySelector('[data-field="location"]').value,
      evidence:card.querySelector('[data-field="evidence"]').value,
      remediation:card.querySelector('[data-field="remediation"]').value,
      conditions:[...card.querySelectorAll('[data-condition]:checked')].map(input => input.value),
    }));
    const preferred = $('preferred-due').value;
    return {...order, title:$('order-title').value, responsible_person:$('responsible-person').value,
      notes:$('order-notes').value, preferred_due_at:preferred ? new Date(preferred).toISOString() : null, hazards};
  }
  function render() {
    ++previewGeneration; previewOverview = null;
    const busy = annotationBusy(), locked = order.status !== '待确认' || busy, disabled = locked ? 'disabled' : '';
    $('order-status').textContent = order.status; $('order-status').className = `badge ${order.status === '待确认' ? 'pending' : order.status === '已闭环' ? 'done' : 'neutral'}`;
    const states = ['待确认','待整改','待复核','已闭环'], index = states.indexOf(order.status);
    $('order-stepper').innerHTML = states.map((s,i) => `<span class="order-step ${i===index ? 'active' : i<index ? 'passed' : ''}"><span class="step-dot">${i<index ? '✓' : i+1}</span>${s}</span>`).join('');
    const located = order.hazards.filter(hasSingleBox).length;
    if ($('annotation-status')) $('annotation-status').textContent = busy ? (order.annotation_status==='queued' ? '红框标注已排队，请稍候。' : '主 Agent 正在定位隐患区域…') :
      order.annotation_status==='failed' ? '标注未完成，可重试；隐患文字与工单状态已保留。' : `已标注 ${located} / ${order.hazards.length} 条隐患，可放大核对。`;
    if ($('annotate-order')) {
      $('annotate-order').textContent = busy ? '正在生成红框…' : located ? '重新标注红框' : '生成隐患红框';
      $('annotate-order').disabled = busy || !order.hazards.length;
    }
    const dueText = order.due_at ? timeLabel(order.due_at) : '下发时确定';
    $('order-editor').innerHTML = `
      ${order.requires_manual_review && !order.manually_verified ? '<div class="manual-notice">待人工确认：请核对照片与条款，补齐或修正隐患内容，再确认下发。</div>' : ''}
      ${order.stop_work_immediately ? '<div class="stop-work-notice">重大隐患：立即停止相关作业。</div>' : ''}
      <div class="order-form-row single"><div><label class="field-label" for="order-title">工单标题</label><input id="order-title" maxlength="120" required value="${E(order.title)}" ${disabled}></div></div>
      <div class="order-form-row"><div><label class="field-label">整改责任岗位</label><div class="order-role-label">${E(order.responsible)}</div></div><div><label class="field-label" for="responsible-person">责任人姓名 / 联系方式（选填）</label><input id="responsible-person" maxlength="120" value="${E(order.responsible_person)}" ${disabled} placeholder="可补充具体联系人"></div></div>
      <div class="deadline-summary"><strong>整改截止：${E(dueText)}</strong><small>${order.issued_at ? `已于 ${E(timeLabel(order.issued_at))} 确认下发。` : order.due_at ? '已有自发现时起算的期限；确认下发不会重置计时。' : `通知下发后起算。如现在下发，预计最早截止 ${E(timeLabel(order.preview_due_at))}。`}</small></div>
      ${order.hazards.length ? order.hazards.map((h,i) => hazardCard(h,i,disabled)).join('') : '<p class="annotation-placeholder">所有隐患已删除，可保存为空草稿，不能下发。</p>'}
      ${!locked ? '<button type="button" class="add-hazard" id="add-hazard">＋ 增加一条隐患</button>' : ''}
      <div class="order-form-row single"><div><label class="field-label" for="preferred-due">指定更早的截止时间（选填）</label><input type="datetime-local" id="preferred-due" value="${E(inputValue(order.preferred_due_at))}" ${disabled}><p class="deadline-note">只能提前，不能延长知识库规定的期限。此输入使用浏览器当地时间；工单时间显示为 ${E(zone)}。</p></div></div>
      <label class="field-label" for="order-notes">安全员备注</label><textarea id="order-notes" maxlength="4000" rows="3" ${disabled} placeholder="记录现场核查情况、补充要求等">${E(order.notes)}</textarea>
      ${order.completion_note ? `<div class="completion-record"><strong>整改记录 · ${E(timeLabel(order.completed_at))}</strong><p>${E(order.completion_note)}</p><a href="/api/officer/orders/${order.id}/after-image" target="_blank" rel="noopener"><img src="/api/officer/orders/${order.id}/after-image" alt="整改后照片"></a></div>` : ''}
      ${order.review_note ? `<div class="completion-record"><strong>复核记录 · ${E(timeLabel(order.reviewed_at))}</strong><p>${E(order.review_note)}</p></div>` : ''}`;
    $('save-order').hidden = order.status !== '待确认'; $('confirm-order').hidden = order.status !== '待确认'; $('complete-order').hidden = order.status !== '待整改'; $('review-order').hidden = order.status !== '待复核';
    ['save-order','confirm-order','complete-order','review-order','download-word','print-order'].forEach(id=>$(id).disabled=busy);
    updateSourcePhoto();
    $('order-editor').querySelectorAll('input,textarea,select').forEach(input => input.addEventListener('input', markDirty));
    $('order-editor').querySelectorAll('[data-field="code"]').forEach(input => input.addEventListener('change', () => {
      order = readForm(); const i = Number(input.closest('.hazard-card').dataset.index), rule = catalog.find(h => h.code === input.value);
      Object.assign(order.hazards[i], {name:rule.name, remediation:rule.remediation, conditions:[], level:'保存后计算', basis:[], deadline_hours:null, due_at:null, annotated_image:null, bounding_boxes:[], annotation_status:'stale'});
      draftGeometryChanged=true; markDirty(); render();
    }));
    $('add-hazard')?.addEventListener('click', () => {
      order = readForm(); const first = catalog[0]; order.hazards.push({code:first.code,name:first.name,location:'',evidence:'',remediation:first.remediation,conditions:[],level:'保存后计算',basis:[]}); draftGeometryChanged=true; markDirty(); render();
    });
    $('order-editor').querySelectorAll('[data-remove-hazard]').forEach(button => button.addEventListener('click', () => { order = readForm(); order.hazards.splice(Number(button.dataset.removeHazard),1); draftGeometryChanged=true; markDirty(); render(); }));
    if(useDraftImages()) drawDraftAnnotations();
  }
  function hazardCard(h,i,disabled) {
    const rule = catalog.find(c => c.code === h.code) || catalog[0];
    return `<article class="hazard-card" data-index="${i}"><div class="hazard-card-head"><strong>隐患 ${i+1}</strong>${(h.needs_manual_review || h.status==='待人工确认') && !order.manually_verified ? '<span class="badge pending">待人工确认</span>' : ''}<span class="badge ${h.level === '重大' ? 'danger' : h.level === '较大' ? 'pending' : 'neutral'}">${E(h.level || '保存后计算')}</span>${!disabled ? `<button type="button" class="remove-hazard" data-remove-hazard="${i}" aria-label="移除第 ${i+1} 条隐患">${xIcon}</button>` : ''}</div><div class="hazard-card-body">
      <label class="field-label" for="hazard-code-${i}">隐患类型</label><select id="hazard-code-${i}" data-field="code" ${disabled}>${catalog.map(c => `<option value="${E(c.code)}" ${c.code===h.code ? 'selected' : ''}>${E(c.code)} · ${E(c.name)}</option>`).join('')}</select>
      <label class="field-label" for="hazard-location-${i}">照片中的位置</label><input id="hazard-location-${i}" data-field="location" value="${E(h.location)}" maxlength="600" required ${disabled} placeholder="请明确到照片中的对象和位置">
      <label class="field-label" for="hazard-evidence-${i}">隐患现状与证据</label><textarea id="hazard-evidence-${i}" data-field="evidence" maxlength="2000" rows="2" required ${disabled}>${E(h.evidence)}</textarea>
      ${hasSingleBox(h) ? `<figure class="hazard-annotation"><a href="${useDraftImages() ? `/api/officer/records/${recordId}/image` : `/api/officer/orders/${orderId}/hazards/${i}/image?v=${encodeURIComponent(h.annotated_image)}`}" target="_blank" rel="noopener"><img src="${useDraftImages() ? `/api/officer/records/${recordId}/image` : `/api/officer/orders/${orderId}/hazards/${i}/image?v=${encodeURIComponent(h.annotated_image)}`}" alt="隐患 ${i+1} ${E(h.code)} 的红框位置图"></a><figcaption>红框 ${i+1}.${E(h.code)} 表示本条${h.status==='待人工确认'&&!order.manually_verified ? '待人工确认的疑似' : ''}隐患区域，点击可放大。</figcaption></figure>` : `<p class="annotation-placeholder">${E(h.annotation_reason || '暂无红框标注，可点击上方按钮生成。')}</p>`}
      ${rule.conditions.length ? `<span class="field-label">已核实的从重场景</span><div class="condition-options">${rule.conditions.map(c => `<label><input type="checkbox" data-condition value="${E(c)}" ${(h.conditions||[]).includes(c)?'checked':''} ${disabled}>${E(c)}</label>`).join('')}</div>` : ''}
      <label class="field-label" for="hazard-remediation-${i}">具体整改要求</label><textarea id="hazard-remediation-${i}" data-field="remediation" maxlength="3000" rows="3" required ${disabled}>${E(h.remediation)}</textarea>
      <div class="hazard-basis"><strong>整改期限：</strong>${h.deadline_hours ? `自${E(h.deadline_start)}起 ${E(h.deadline_hours)} 小时内${h.due_at ? ` · 截止 ${E(timeLabel(h.due_at))}` : ''}` : '保存后按知识库重新计算'}<br><strong>依据条款：</strong>${(h.basis||[]).map(b=>`${E(b.file)} ${E(b.clause)}`).join('；') || '保存后自动匹配条款'}</div></div></article>`;
  }
  async function loadEvents() {
    const data = await api(`/api/officer/orders/${orderId}`);
    $('activity-panel').hidden = false;
    $('activity-list').innerHTML = data.events.map(event => `<div class="activity-item"><strong>${E(event.action)}</strong><small>${E(timeLabel(event.created_at))} · ${E(event.actor)}</small></div>`).join('');
  }
  async function save() {
    if (order.status !== '待确认' || !window.sspOrderDirty) return;
    if (!$('order-form').reportValidity()) throw new Error('请补齐工单中的必填内容。');
    if (saving) throw new Error('正在保存，请稍候。');
    saving = true;
    try {
      const changes = readForm(), data = await api(`/api/officer/orders/${orderId}`, {method:'PATCH',body:JSON.stringify(changes)});
      order = data.order; window.sspOrderDirty = false; draftGeometryChanged=false; $('save-status').textContent = '已保存'; $('save-status').classList.remove('dirty'); render();
      loadEvents().catch(() => {});
    } finally { saving = false; }
  }
  async function pollAnnotations() {
    clearTimeout(annotationTimer);
    if (!annotationBusy()) return;
    try {
      const data = await api(`/api/officer/orders/${orderId}`); order=data.order; render();
      if (!annotationBusy()) { await loadEvents(); SSP.toast(order.annotated_image ? '隐患红框标注已更新' : '未能完成定位，可核对文字位置后重试'); return; }
    } catch (error) { $('annotation-status').textContent = error.message; }
    annotationTimer=setTimeout(pollAnnotations,2500);
  }
  $('annotate-order')?.addEventListener('click',async()=>{
    SSP.error($('order-error'),''); $('annotate-order').disabled=true;
    try {
      await save();
      const data=await api(`/api/officer/orders/${orderId}/annotate`,{method:'POST',body:JSON.stringify({revision:order.revision})});
      order=data.order; render(); pollAnnotations();
    } catch(error) { SSP.error($('order-error'),error.message); $('annotate-order').disabled=false; }
  });
  $('order-form')?.addEventListener('submit', async event => { event.preventDefault(); SSP.error($('order-error'), '');
    try { await save(); SSP.toast('工单已保存'); } catch (error) { SSP.error($('order-error'), error.message); }
  });
  $('confirm-order')?.addEventListener('click', async () => {
    SSP.error($('order-error'), '');
    try {
      await save();
      if (!order.hazards.length) throw new Error('请先添加并保存已核实的隐患。');
      $('confirm-summary').innerHTML = `工单：${E(order.number)}<br>隐患：${order.hazards.length} 条<br>整改责任人：${E(order.responsible)} ${E(order.responsible_person)}<br>预计最早截止：${E(timeLabel(order.preview_due_at))}`;
      $('manual-check-label').hidden = !order.requires_manual_review; $('manual-check').checked = false; SSP.error($('confirm-error'), ''); $('confirm-dialog').showModal();
    } catch (error) { SSP.error($('order-error'), error.message); }
  });
  $('issue-now')?.addEventListener('click', async () => {
    const button = $('issue-now'); button.disabled = true; SSP.error($('confirm-error'), '');
    try {
      const data = await api(`/api/officer/orders/${orderId}/confirm`, {method:'POST',body:JSON.stringify({revision:order.revision,manually_verified:$('manual-check').checked})});
      order=data.order; render(); $('confirm-dialog').close(); await loadEvents(); SSP.toast('工单已确认下发，进入待整改状态');
    } catch (error) { SSP.error($('confirm-error'), error.message); } finally { button.disabled=false; }
  });
  $('download-word')?.addEventListener('click', async () => { try { await save(); location.assign(`/api/officer/orders/${orderId}/word`); } catch (error) { SSP.error($('order-error'), error.message); } });
  $('print-order')?.addEventListener('click', async () => {
    const preview = window.open('about:blank', '_blank');
    try { await save(); if (preview) { preview.opener=null; preview.location.href=`/officer/orders/${orderId}/print`; } else SSP.toast('请允许浏览器打开打印页面。'); }
    catch (error) { preview?.close(); SSP.error($('order-error'), error.message); }
  });
  $('complete-order')?.addEventListener('click', () => { SSP.error($('completion-error'), ''); $('complete-dialog').showModal(); });
  $('completion-form')?.addEventListener('submit', async event => {
    event.preventDefault(); const button=event.submitter; button.disabled=true; SSP.error($('completion-error'), '');
    try { const body=new FormData(event.currentTarget); body.append('revision',order.revision); const data=await api(`/api/officer/orders/${orderId}/complete`,{method:'POST',body}); order=data.order; render(); $('complete-dialog').close(); await loadEvents(); SSP.toast('整改记录已提交，等待安全员复核'); }
    catch (error) { SSP.error($('completion-error'),error.message); } finally { button.disabled=false; }
  });
  $('review-order')?.addEventListener('click', () => { SSP.error($('review-error'), ''); $('review-dialog').showModal(); });
  $('review-form')?.addEventListener('submit', async event => {
    event.preventDefault(); const decision=event.submitter.value, buttons=[...event.currentTarget.querySelectorAll('button')]; buttons.forEach(b=>b.disabled=true); SSP.error($('review-error'), '');
    try { const data=await api(`/api/officer/orders/${orderId}/review`,{method:'POST',body:JSON.stringify({revision:order.revision,decision,note:$('review-note').value})}); order=data.order; render(); $('review-dialog').close(); await loadEvents(); SSP.toast(decision==='pass'?'复核通过，工单已闭环':'工单已退回整改，原期限继续有效'); }
    catch (error) { SSP.error($('review-error'),error.message); } finally { buttons.forEach(b=>b.disabled=false); }
  });
  $('enlarge-photo')?.addEventListener('click',()=> $('photo-dialog').showModal());
  $('show-original-photo')?.addEventListener('click',()=>{photoMode='original';updateSourcePhoto();});
  $('show-annotated-photo')?.addEventListener('click',()=>{photoMode='annotated';updateSourcePhoto();});
  $('retry-record')?.addEventListener('click',async event=>{ event.currentTarget.disabled=true; try { await api(`/api/officer/records/${recordId}/retry`,{method:'POST'}); location.reload(); } catch(error) { SSP.toast(error.message); event.currentTarget.disabled=false; } });
  $('create-manual-order')?.addEventListener('click',async event=>{ event.currentTarget.disabled=true; try { await api(`/api/officer/records/${recordId}/order`,{method:'POST'}); location.reload(); } catch(error) { SSP.toast(error.message); event.currentTarget.disabled=false; } });
  if (['queued','processing'].includes(state.dataset.jobStatus)) {
    const timer=setInterval(async()=> { if (document.hidden) return; try { const data=await api(`/api/officer/records/${recordId}`); if (!['queued','processing'].includes(data.record.status)) { clearInterval(timer); location.reload(); } } catch {} },3000);
  }
  if (orderId) {
    Promise.all([api(`/api/officer/orders/${orderId}`),api('/api/officer/catalog')]).then(([data,rules])=> { order=data.order; catalog=rules.catalog; zone=rules.timezone; render(); if(annotationBusy()) pollAnnotations(); return loadEvents(); }).catch(error=> { $('order-editor').textContent=error.message; });
  }
  window.addEventListener('beforeunload',event=> { if (window.sspOrderDirty) { event.preventDefault(); event.returnValue=''; } });
})();
