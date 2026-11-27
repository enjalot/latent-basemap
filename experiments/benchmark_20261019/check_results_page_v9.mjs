import { chromium } from '/home/enjalot/code/latent-basemap/web/node_modules/playwright-core/index.mjs'
import fs from 'node:fs'
import crypto from 'node:crypto'

const root = '/data2/latent-basemap-research/benchmark-20261019'
const out = `${root}/reports/accepted-results/browser-review-v9`
fs.mkdirSync(out, { recursive: false })
const browser = await chromium.launch({
  executablePath: '/home/enjalot/.cache/ms-playwright/chromium-1234/chrome-linux64/chrome',
  headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
})
const page = await browser.newPage({ viewport: { width: 1280, height: 1100 } })
const errors = []
page.on('pageerror', error => errors.push(String(error)))
const assert = (ok, message) => { if (!ok) throw new Error(message) }
try {
  await page.goto('http://gsv.local:5194/explorations-benchmark', { waitUntil: 'domcontentloaded' })
  await page.getByText('Accepted scores and uncertainty', { exact: true }).scrollIntoViewIfNeeded()
  const figure = page.locator('.bench-results')
  await figure.waitFor({ state: 'visible', timeout: 20000 })
  const table = figure.getByRole('table', { name: 'Accepted benchmark estimates' })
  await table.waitFor({ state: 'visible' })
  assert(await figure.locator('select').count() === 5, 'Five filters must exist')
  const base = 'http://gsv.local:5194'
  const pointer = await (await page.request.get(`${base}/benchmark-20261019/accepted/latest.json`)).json()
  const response = await page.request.get(base + pointer.viewer)
  const viewerBytes = await response.body()
  assert(crypto.createHash('sha256').update(viewerBytes).digest('hex') === pointer.viewer_sha256, 'Viewer hash')
  const data = JSON.parse(viewerBytes.toString())
  assert(data.score_rows.length === 369 * 6, 'Final snapshot has exactly 369 reviewed panels at six budgets')
  assert(data.cells.filter(c => c.status === 'complete').length === 36, 'Final scientific completion coverage')
  assert(data.cells.filter(c => c.status === 'complete' && c.pilot_only).length === 24, 'All pilot scope preserved')
  const values = { dataset: 'openalex-denseon', training_rows: 2000000,
    query_role: 'dev_queries', reference_panel: 'ref_train_2m', budget_label: 'B250' }
  const defaultScores = data.score_rows.filter(row => Object.entries(values).every(([k,v]) => row[k] === v))
  const defaultText = await table.innerText()
  for (const row of defaultScores) assert(defaultText.includes(`${(100 * row.mean_recall).toFixed(3)}%`), 'Default exact score formatting')
  assert(defaultScores.length === 4, 'Initial accepted snapshot has four OpenAlex methods')
  const plotPointer = await (await page.request.get(`${base}/benchmark-20261019/figures/latest.json`)).json()
  for (const [name, url] of Object.entries(plotPointer.downloads)) {
    const res = await page.request.get(base + url)
    assert(res.ok(), `Figure download status: ${name}`)
    const actual = await res.body()
    const local = fs.readFileSync('/home/enjalot/.agent/moonshine/basemap-research-arcs/public' + url)
    assert(actual.equals(local), `Figure exact bytes: ${name}`)
  }
  assert(await figure.getByRole('link', { name: 'development SVG', exact: true }).isVisible(), 'Figure downloads visible')
  assert(await figure.locator('g.bench-results-interval line').count() >= 9, 'CI bars have visible endpoint whiskers')
  await figure.screenshot({ path: `${out}/default-openalex2m.png` })
  await figure.getByRole('combobox', { name: 'Retrieval budget' }).selectOption('fraction_0.1pct')
  await figure.getByRole('combobox', { name: 'Query set' }).selectOption('test_queries')
  assert((await table.innerText()).includes('No accepted score'), 'Incomplete held-out methods must remain visible')
  await figure.getByRole('combobox', { name: 'Embedding space' }).selectOption('jina-multilingual')
  await figure.getByRole('combobox', { name: 'Training rows' }).selectOption('524288')
  assert(await figure.getByText('Pilot scope.', { exact: true }).isVisible(), 'Pilot disclaimer')
  assert(await table.locator('tbody tr').count() === 3, 'Three registered pilot methods')
  await figure.getByRole('combobox', { name: 'Embedding space' }).selectOption('minilm-wikipedia-en')
  await figure.getByRole('combobox', { name: 'Training rows' }).selectOption('4000000')
  assert((await table.innerText()).match(/No accepted score/g)?.length === 3, 'All blocked 4M methods stay visible')
  assert((await table.innerText()).match(/blocked/g)?.length === 3, 'Structural blocks stay explicit')
  for (const name of ['accepted-scores.csv','accepted-report-intervals.csv','matrix-status.json']) {
    const res = await page.request.get(base + data.downloads[name])
    assert(res.ok(), `Download status: ${name}`)
    const actual = await res.body()
    const local = fs.readFileSync('/home/enjalot/.agent/moonshine/basemap-research-arcs/public' + data.downloads[name])
    assert(actual.equals(local), `Download exact bytes: ${name}`)
  }
  assert(await page.getByRole('heading', { name: 'What the reviewed comparisons show', exact: true }).count() === 1, 'Reviewed comparison prose present')
  for (const label of ['accepted scores', 'interval table', 'resource table (CSV)', 'full JSON evidence', 'independent review']) {
    const link = page.getByRole('link', { name: label, exact: true })
    assert(await link.count() === 1, `Article evidence link: ${label}`)
    const url = await link.getAttribute('href')
    const res = await page.request.get(base + url)
    assert(res.ok(), `Article evidence download: ${label}`)
    assert(!(res.headers()['content-type'] || '').includes('text/html'), `Article link is an artifact, not an HTML fallback: ${label}`)
  }
  assert(plotPointer.export_sha256 === data.export_sha256, 'Figures match accepted export')
  const articleText = await page.locator('body').innerText()
  assert(articleText.includes('+4.77 percentage points') && articleText.includes('−2.60 points'), 'Reviewed Wikipedia and FineWeb paired comparisons')
  assert(!articleText.includes('comparison intervals remain unavailable in this snapshot'), 'Superseded comparison caveat removed')

  for (const dataset of ['monet-dino-full', 'minilm-mix', 'monet-dino-pca768']) {
    await figure.getByRole('combobox', { name: 'Embedding space' }).selectOption(dataset)
    await figure.getByRole('combobox', { name: 'Training rows' }).selectOption('2000000')
    await figure.getByRole('combobox', { name: 'Query set' }).selectOption('test_queries')
    await figure.getByRole('combobox', { name: 'Retrieval budget' }).selectOption('B250')
    const rows = data.score_rows.filter(r => r.dataset === dataset && r.training_rows === 2000000 && r.query_role === 'test_queries' && r.reference_panel === 'ref_train_2m' && r.budget_label === 'B250')
    assert(rows.length === (dataset === 'monet-dino-pca768' ? 3 : 1), `Final held-out coverage ${dataset}`)
    const shown = await table.innerText()
    for (const row of rows) assert(shown.includes(`${(100 * row.mean_recall).toFixed(3)}%`), `Final exact held-out values ${dataset}`)
  }
  const costs = await (await page.request.get(`${base}/benchmark-20261019/costs/latest.json`)).json()
  for (const file of Object.values(costs.files)) {
    const res = await page.request.get(base + file.url)
    assert(res.ok(), 'Final cost download status')
    assert(crypto.createHash('sha256').update(await res.body()).digest('hex') === file.sha256, 'Final cost download exact SHA')
  }
  assert(Math.abs(costs.totals.gpu_stage_seconds / 3600 - 16.250478354988154) < 1e-9, 'Final GPU cost reconciled')

  const densityImage = page.getByRole('img', { name: 'OpenAlex density curves at fixed and proportional retrieval budgets, with separate map-growth diagnostics.' })
  assert(await densityImage.count() === 1, 'Density and growth image present')
  await densityImage.scrollIntoViewIfNeeded()
  assert(await densityImage.evaluate(img => img.complete && img.naturalWidth > 0), 'Density figure loads')
  for (const label of ['SVG', 'PNG', 'values and provenance']) {
    const link = page.locator('a[href^="/benchmark-20261019/figures/openalex-density-growth-v1-20261020T1125Z/"]').filter({ hasText: new RegExp('^' + label + '$') })
    assert(await link.count() === 1, `Unique density link ${label}`)
    const url = await link.getAttribute('href')
    const res = await page.request.get(base + url)
    assert(res.ok() && !(res.headers()['content-type'] || '').includes('text/html'), `Density artifact ${label}`)
    assert((await res.body()).equals(fs.readFileSync('/home/enjalot/.agent/moonshine/basemap-research-arcs/public' + url)), `Density exact bytes ${label}`)
  }
  await densityImage.screenshot({ path: `${out}/density-growth.png` })
  await page.setViewportSize({ width: 390, height: 844 })
  await figure.getByRole('combobox', { name: 'Embedding space' }).selectOption('openalex-denseon')
  await figure.getByRole('combobox', { name: 'Training rows' }).selectOption('2000000')
  await figure.screenshot({ path: `${out}/mobile-openalex2m.png` })
  assert(errors.length === 0, `Browser errors: ${errors.join('; ')}`)
  const result = { status: 'passed', failures: [], viewer: pointer,
    checked: ['five filters', 'exact default values', 'fractional budget and held-out role', 'pilot scope',
      'blocked cells', 'exact download bytes', 'mobile rendering'], page_errors: errors }
  fs.writeFileSync(`${out}/review.json`, JSON.stringify(result, null, 2), { flag: 'wx' })
  console.log(JSON.stringify(result))
} finally { await browser.close() }
