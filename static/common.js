'use strict';
window.SSP = {
  escape(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); },
  async api(path, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set('X-CSRF-Token', document.querySelector('meta[name="csrf-token"]').content);
    if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
    let response;
    try { response = await fetch(path, {...options, headers, credentials:'same-origin'}); }
    catch { throw new Error('网络连接失败，请检查连接后重试。'); }
    let data;
    try { data = await response.json(); } catch { throw new Error('服务暂时无法响应，请稍后重试。'); }
    if (!response.ok) {
      if (response.status === 401 && location.pathname.startsWith('/officer') && !location.pathname.endsWith('/login')) location.assign('/officer/login');
      const error = new Error(data.error || '操作未完成，请重试。'); error.status = response.status; throw error;
    }
    return data;
  },
  toast(message) {
    const toast = document.getElementById('toast');
    toast.textContent = message; toast.hidden = false;
    clearTimeout(this.toastTimer); this.toastTimer = setTimeout(() => { toast.hidden = true; }, 3500);
  },
  formatTime(value, zone) {
    if (!value) return '下发时确定';
    return new Intl.DateTimeFormat('zh-CN', {timeZone:zone || undefined, year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false}).format(new Date(value)).replaceAll('/', '-');
  },
  error(element, message) { element.textContent = message || ''; element.hidden = !message; },
};
document.querySelectorAll('[data-close-dialog]').forEach(button => button.addEventListener('click', () => button.closest('dialog').close()));
document.querySelectorAll('dialog').forEach(dialog => dialog.addEventListener('click', event => { if (event.target === dialog && (event.clientX < dialog.getBoundingClientRect().left || event.clientX > dialog.getBoundingClientRect().right || event.clientY < dialog.getBoundingClientRect().top || event.clientY > dialog.getBoundingClientRect().bottom)) dialog.close(); }));
document.getElementById('browser-print')?.addEventListener('click', () => window.print());
