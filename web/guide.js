"use strict";

const queue = document.getElementById("queue");
if (queue) {
  const rows = Array.from(queue.tBodies[0].rows);
  const statusPicker = document.getElementById("status");
  const search = document.getElementById("query");
  const count = document.getElementById("count");
  const statuses = new Set();
  for (const row of rows) {
    const state = row.cells[3].textContent.trim();
    statuses.add(state);
    row.dataset.state = state;
    row.cells[3].classList.add("state");
    row.cells[2].classList.add("priority");
  }
  for (const state of statuses) statusPicker.add(new Option(state, state));
  function filter() {
    let matches = 0;
    const text = search.value.trim().toLowerCase();
    for (const row of rows) {
      const ready = statusPicker.selectedIndex === 0 || row.dataset.state === statusPicker.value;
      row.hidden = !ready || !row.textContent.toLowerCase().includes(text);
      if (!row.hidden) matches++;
    }
    count.textContent = matches
      ? "显示 " + matches + " / " + rows.length + " 项"
      : "没有匹配的任务";
  }
  statusPicker.addEventListener("change", filter);
  search.addEventListener("input", filter);
  document.querySelector(".filters").hidden = false;
  filter();
}
