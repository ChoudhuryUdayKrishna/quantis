'use strict';
const el = id => document.getElementById(id);
const palette = ['#70e5cc', '#91aeff', '#ffc882', '#cc9cf4', '#7787a7'];
const pct = n => n === null ? '—' : (n * 100).toFixed(2) + '%';
const money = n => n.toLocaleString('en-US', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2
});
const ratio = n => n === null ? '—' : n.toFixed(2);
let menu, portfolio = true,
  data, key, view = 0,
  version = 0;
const buttons = [...document.querySelectorAll('#tabs button')];
const base = () => portfolio ? 'Equal weight' : 'Buy and hold';

function choices(id, values, labels, index) {
  const field = el(id);
  field.replaceChildren(...values.map((v, i) => new Option(labels[i], v)));
  field.selectedIndex = index;
}

function mode(multi) {
  portfolio = multi;
  el('portfolio').setAttribute('aria-pressed', String(multi));
  el('single').setAttribute('aria-pressed', String(!multi));
  el('kind').textContent = multi ? 'Allocation method' : 'Trading rule';
  el('period').textContent = multi ? 'Rebalance every' : 'Instrument';
  const names = multi ? menu.methods : menu.strategies;
  choices('model', names.map((_, i) => i), names, multi ? 1 : 0);
  const options = multi ? menu.intervals : menu.assets;
  choices('universe', options, options.map(x => multi ? x + ' sessions' : x), 0);
  selectRun();
}

async function selectRun() {
  const request = ++version;
  key = [portfolio ? 'p' : 's', el('model').value, el('universe').value, el('cost').value].join('-');
  el('save').removeAttribute('href');
  el('notice').textContent = 'Loading run…';
  el('results').hidden = true;
  try {
    const response = await fetch('runs/' + key + '.json');
    if (!response.ok) throw Error();
    const result = await response.json();
    if (version !== request) return;
    data = result;
    el('results').hidden = false;
    el('notice').textContent = '';
    el('save').href = 'runs/' + key + '.zip';
    el('save').download = 'quantis-' + key + '.zip';
    render();
  } catch (error) {
    if (version === request) el('notice').textContent = 'Unable to display this run. Refresh to retry.';
  }
}

function render() {
  const stats = data.stats;
  const numbers = [
    ['Net return', pct(stats['Total return'])],
    ['Annual volatility', pct(stats.Volatility)],
    ['Max drawdown', pct(stats['Max drawdown'])],
    ['Sharpe ratio', ratio(stats.Sharpe)]
  ];
  el('metrics').innerHTML = numbers.map(([label, n]) => `<div class="metric"><span>${label}</span><b>${n}</b></div>`).join('');
  el('dates').textContent = data.dates[0] + '  —  ' + data.dates.at(-1) + '   ·   ' + (portfolio ? 'Out of sample' : 'Full sample');
  el('baseline').textContent = base();
  const rows = [
    ['Total return', pct],
    ['CAGR', pct],
    ['Max drawdown', pct],
    ['Expected shortfall', pct, 'Daily expected shortfall (95%)'],
    ['Trades', String, 'Filled orders'],
    ['Costs', money, 'Trading costs']
  ];
  el('table').innerHTML = rows.map(([k, fmt, label]) => `<tr><td>${label||k}</td><td>${fmt(stats[k])}</td><td>${fmt(data.benchmark[k])}</td></tr>`).join('');
  el('weights').innerHTML = Object.entries(data.weights).map(([name, series], i) => {
    const value = series.at(-1);
    return `<div class="barlabel"><span>${name}</span><span>${pct(value)}</span></div><div class="track"><div style="width:${100*value}%;background:${palette[i]}"></div></div>`;
  }).join('');
  const rules = ['20- and 80-session moving averages.', '80-session momentum with a 20-session hold.', '80-session mean reversion with entry at −1.5 standard deviations and exit at −0.25.', '15% annual volatility target based on 80 sessions.', 'Invest once at the second open.'];
  el('info').textContent = (portfolio ? 'Rolling 252-session return history. Benchmark rebalances on the same dates. ' + (data.settings.method === 'Volatility target' ? '12% volatility ceiling. ' : '') : rules[Number(el('model').value)] + ' ') + 'Annual risk-free rate 3%.';
  draw();
}

function draw() {
  buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === view)));
  el('chartTitle').textContent = ['Account value', 'Drawdown from peak', 'Closing weights'][view];
  const lines = view === 2 ? Object.entries(data.weights) : [
    [portfolio ? data.settings.method : data.settings.strategy, view ? data.drawdown : data.equity],
    [base() + ' benchmark', view ? data.baseDrawdown : data.base]
  ];
  const traces = lines.map(([name, y], i) => ({
    x: data.dates,
    y,
    name,
    mode: 'lines',
    type: 'scatter',
    line: {
      color: palette[i],
      width: view === 2 ? 0.8 : 2,
      dash: view !== 2 && i === 1 ? 'dot' : 'solid'
    },
    stackgroup: view === 2 ? 'weights' : undefined,
    hovertemplate: (view ? '%{y:.2%}' : '%{y:,.2f}') + '<extra>' + name + '</extra>'
  }));
  const axis = {
    gridcolor: '#233248',
    zerolinecolor: '#40536b',
    fixedrange: true,
    automargin: true
  };
  Plotly.react('plot', traces, {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: {
      l: 15,
      r: 13,
      b: 15,
      t: 10
    },
    font: {
      family: 'system-ui',
      color: '#a9bbd5',
      size: 11
    },
    hovermode: 'x unified',
    hoverlabel: {
      bgcolor: '#101d33',
      font: {
        color: '#f3f8ff'
      }
    },
    legend: {
      orientation: 'h',
      y: -0.16,
      x: 0
    },
    xaxis: {
      ...axis,
      type: 'date',
      nticks: 6
    },
    yaxis: {
      ...axis,
      tickformat: view ? '.0%' : ',.0f',
      range: view === 2 ? [0, 1] : undefined
    }
  }, {
    displayModeBar: false,
    responsive: true,
    scrollZoom: false
  });
}
fetch('menu.json').then(r => r.json()).then(options => {
  menu = options;
  choices('cost', menu.costs, menu.costs.map(n => n + ' bp'), 1);
  el('portfolio').onclick = () => mode(true);
  el('single').onclick = () => mode(false);
  for (const id of ['model', 'universe', 'cost']) el(id).onchange = selectRun;
  buttons.forEach((button, i) => button.onclick = () => {
    view = i;
    draw()
  });
  mode(true);
}).catch(() => el('notice').textContent = 'Unable to load the demo. Please refresh.');
