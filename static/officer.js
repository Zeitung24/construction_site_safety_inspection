'use strict';
document.getElementById('logout-button')?.addEventListener('click', async () => {
  if (window.sspOrderDirty && !confirm('工单有尚未保存的修改，仍然退出吗？')) return;
  try { await SSP.api('/api/officer/logout', {method:'POST'}); window.sspOrderDirty = false; location.assign('/officer/login'); }
  catch (error) { SSP.toast(error.message); }
});
document.querySelectorAll('.refresh-page').forEach(button => button.addEventListener('click', () => {
  if (window.sspOrderDirty && !confirm('刷新会丢失尚未保存的修改，仍然刷新吗？')) return;
  window.sspOrderDirty = false; location.reload();
}));
document.getElementById('mobile-menu')?.addEventListener('click', () => { document.getElementById('sidebar').classList.add('open'); document.getElementById('sidebar-overlay').hidden = false; });
document.getElementById('sidebar-overlay')?.addEventListener('click', () => { document.getElementById('sidebar').classList.remove('open'); document.getElementById('sidebar-overlay').hidden = true; });
SSP.api('/api/officer/health').then(data => {
  const element = document.getElementById('model-status'); if (!element) return;
  element.classList.add(data.available ? 'connected' : 'unavailable'); element.lastElementChild.textContent = data.available ? '双 Agent 服务已连接' : 'AI 服务暂未就绪';
  element.title = `识别：${data.main_model}\n审核：${data.audit_model}`;
}).catch(() => { const element = document.getElementById('model-status'); if (element) element.lastElementChild.textContent = 'AI 服务状态暂不可用'; });
if (Number(document.getElementById('dashboard-state')?.dataset.processing) > 0) {
  setInterval(() => { if (!document.hidden && !['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) location.reload(); }, 9000);
}
