// Shared feature menu: adds a "Chức năng ▾" switcher next to the page title of every web page.
(() => {
  'use strict';
  const here = document.currentScript.src.replace(/nav\.js.*$/, '');
  const PAGES = [
    { href: 'index.html', title: 'Trang chủ', sub: 'Tổng quan các chức năng' },
    { href: 'uav-monitor/index.html', title: 'Bản đồ bay 3D & ô nhiễm', sub: 'Đề tài NCKH 2027' },
    { href: 'fire-ai/index.html', title: 'AI dò đám cháy & checkpoint', sub: 'Vòng tròn lửa, đánh dấu vị trí' },
    { href: 'mission/index.html', title: 'Nhiệm vụ tự động', sub: 'Cất cánh → thả bóng → hạ cánh', soon: true },
    { href: 'simulation/index.html', title: 'Mô phỏng Gazebo', sub: 'Các lượt 200/200', soon: true },
    { href: 'edge/index.html', title: 'AI trên Pi 5 + Hailo-8L', sub: 'Tốc độ trên phần cứng của nhóm', soon: true },
  ];
  const css = `
  .sitemenu { position: relative; margin-left: 6px; }
  .sitemenu summary { list-style: none; cursor: pointer; font-size: 12px; font-weight: 600; color: #2563eb;
    border: 1px solid #dbeafe; background: #eff6ff; padding: 3px 9px; border-radius: 999px; white-space: nowrap; }
  .sitemenu summary::-webkit-details-marker { display: none; }
  .sitemenu .pop { position: absolute; left: 0; top: calc(100% + 6px); z-index: 50; background: #fff; width: 290px;
    border: 1px solid #e2e8f0; border-radius: 12px; box-shadow: 0 12px 32px rgba(15,23,42,.18); padding: 6px; }
  .sitemenu a { display: block; padding: 7px 10px; border-radius: 8px; color: #0f172a; text-decoration: none; }
  .sitemenu a:hover { background: #f1f5f9; }
  .sitemenu a.cur { background: #eff6ff; }
  .sitemenu a b { display: block; font-size: 13px; font-weight: 600; }
  .sitemenu a span { font-size: 11.5px; color: #64748b; }
  .sitemenu a i { font-style: normal; font-size: 10.5px; color: #92400e; background: #fef3c7; border-radius: 999px; padding: 0 6px; margin-left: 4px; }`;
  const st = document.createElement('style');
  st.textContent = css;
  document.head.appendChild(st);
  const cur = location.pathname.replace(/\/$/, '/index.html');
  const menu = document.createElement('details');
  menu.className = 'sitemenu';
  menu.innerHTML = '<summary>Chức năng ▾</summary><div class="pop">' + PAGES.map((p) => {
    const url = new URL(p.href, here);
    const isCur = cur.endsWith(url.pathname);
    return `<a href="${url.href}" class="${isCur ? 'cur' : ''}"><b>${p.title}${p.soon ? '<i>đang làm</i>' : ''}</b><span>${p.sub}</span></a>`;
  }).join('') + '</div>';
  const slot = document.querySelector('.brand-text h1') || document.querySelector('h1');
  if (slot) {
    slot.style.display = 'flex';
    slot.style.alignItems = 'center';
    slot.appendChild(menu);
  }
  document.addEventListener('click', (e) => { if (!menu.contains(e.target)) menu.open = false; });
})();
