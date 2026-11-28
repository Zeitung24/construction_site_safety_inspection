'use strict';
document.getElementById('toggle-password').addEventListener('click', event => {
  const input = document.getElementById('password'), visible = input.type === 'password';
  input.type = visible ? 'text' : 'password'; event.currentTarget.setAttribute('aria-label', visible ? '隐藏密码' : '显示密码');
});
document.getElementById('login-form').addEventListener('submit', async event => {
  event.preventDefault(); const button = document.getElementById('login-button'), error = document.getElementById('login-error');
  button.disabled = true; button.textContent = '正在登录…'; SSP.error(error, '');
  try {
    await SSP.api('/api/officer/login', {method:'POST', body:JSON.stringify({username:document.getElementById('username').value.trim(), password:document.getElementById('password').value})});
    location.assign('/officer');
  } catch (failure) { SSP.error(error, failure.message); button.disabled = false; button.textContent = '登录工作台'; }
});
