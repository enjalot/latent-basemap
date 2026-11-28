/** Validate sampled title packs with extracted, unchanged browser decoder code. */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { gzipSync } from 'node:zlib';
import ts from '/home/enjalot/code/latent-craft/frontend/node_modules/typescript/lib/typescript.js';

const [input, output] = process.argv.slice(2);
if (!input || (!output && input !== '--preflight')) throw Error('Expected input and output directories');
const started = performance.now();
const digest = data => crypto.createHash('sha256').update(data).digest('hex');
const read = name => JSON.parse(fs.readFileSync(path.join(input, name), 'utf8'));
const ensure = (value, message) => { if (!value) throw Error(message); };
const sourcePath = '/home/enjalot/code/latent-craft/frontend/src/text/PackedTextSource.ts';
const typesPath = '/home/enjalot/code/latent-craft/frontend/src/text/types.ts';
const source = fs.readFileSync(sourcePath, 'utf8');
const types = fs.readFileSync(typesPath, 'utf8');
const tree = ts.createSourceFile(sourcePath, source, ts.ScriptTarget.Latest, true);
let decoder, uint, recordMapper;
function visit(node) {
  if (ts.isFunctionDeclaration(node) && node.name?.text === 'decodeTextPage') decoder = node.getText(tree);
  if (ts.isVariableDeclaration(node) && node.name.getText(tree) === 'uint') uint = node.getText(tree);
  if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression)
      && node.expression.expression.getText(tree) === 'records'
      && node.expression.name.text === 'map') recordMapper = node.arguments[0].getText(tree);
  ts.forEachChild(node, visit);
}
visit(tree);
ensure(decoder && uint && recordMapper, 'Browser decoder AST changed');
const moduleSource = `${types}\nconst ${uint};\n${decoder}\nexport function mapPage(records, b, page) { return records.map(${recordMapper}); }\n`;
const compiled = ts.transpileModule(moduleSource, { compilerOptions: {
  target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022,
}}).outputText;
const { decodeTextPage, mapPage } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

// Exercise the actual browser mapper before any data-dependent work.
const fixture = [['Title without a year', 'W123', 0, 'https://openalex.org/W123', 'openalex', 123, '', true]];
const encodedFixture = gzipSync(JSON.stringify(fixture), {level:1});
const fixtureRecords = await decodeTextPage(encodedFixture.buffer.slice(encodedFixture.byteOffset,
  encodedFixture.byteOffset + encodedFixture.byteLength), new AbortController().signal);
const result = mapPage(fixtureRecords, {start:0,rows:1,label:'OpenAlex',language:'und'}, 0);
ensure(result[0].source.label === 'OpenAlex' && result[0].text === fixture[0][0], 'Unknown-year fixture');
let rejected = false;
try { mapPage([[...fixture[0].slice(0,6), null, true]], {start:0,rows:1,label:'OpenAlex',language:'und'}, 0); }
catch { rejected = true; }
ensure(rejected, 'Browser must reject original null label suffix');
if (input === '--preflight') {
  process.stdout.write(JSON.stringify({status:'passed', unknown_year_fixture:true, original_null_rejected:true,
    browser_source_sha256:digest(source), types_source_sha256:digest(types),
    extracted_module_sha256:digest(moduleSource), node:process.version, typescript:ts.version})+'\n');
  process.exit(0);
}

function npy(name, expectedKind) {
  const bytes = fs.readFileSync(path.join(input, name));
  ensure(bytes.subarray(0, 6).equals(Buffer.from([147, 78, 85, 77, 80, 89])), 'NPY magic');
  const major = bytes[6];
  ensure([1, 2].includes(major) && bytes[7] === 0, 'NPY version');
  const start = major === 1 ? 10 : 12;
  const length = major === 1 ? bytes.readUInt16LE(8) : bytes.readUInt32LE(8);
  const header = bytes.subarray(start, start + length).toString('ascii');
  const kind = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const shape = /'shape':\s*\((\d+),\)/.exec(header)?.[1];
  ensure(kind === expectedKind && /'fortran_order':\s*False/.test(header) && shape, 'NPY dtype/order/shape');
  const rows = Number(shape), width = Number(kind.slice(2)), offset = start + length;
  ensure(bytes.length === offset + rows * width, 'NPY payload length');
  return { rows, get: i => width === 8 ? bytes.readBigUInt64LE(offset + i * width) : bytes.readUInt32LE(offset + i * width) };
}

const summary = read('summary.json');
ensure(summary.status === 'complete' && summary.sample_rows === 131072, 'Completed fixed sample required');
for (const [name, item] of Object.entries(summary.root_files)) {
  const bytes = fs.readFileSync(path.join(input, name));
  ensure(bytes.length === item.bytes && digest(bytes) === item.sha256, `Changed ${name}`);
}
const ids = npy('work_ids.u64.npy', '<u8');
const sources = npy('sample_source_rows.u32.npy', '<u4');
const mapRows = npy('sample_map_rows.u32.npy', '<u4');
ensure([ids.rows, sources.rows, mapRows.rows].every(n => n === summary.sample_rows), 'Identity array lengths');
const reports = [];
const signal = new AbortController().signal;
for (const name of ['source_order', 'random_order']) {
  const directory = path.join(input, name);
  const receipt = JSON.parse(fs.readFileSync(path.join(directory, 'complete.json'), 'utf8'));
  for (const [filename, item] of Object.entries(receipt.files)) {
    const data = fs.readFileSync(path.join(directory, filename));
    ensure(data.length === item.bytes && digest(data) === item.sha256, `Changed ${name}/${filename}`);
  }
  const data = fs.readFileSync(path.join(directory, 'pages.bin'));
  const index = fs.readFileSync(path.join(directory, 'pages.idx'));
  const hashes = fs.readFileSync(path.join(directory, 'hashes.bin'));
  const order = npy(`${name}/order.u32.npy`, '<u4');
  ensure(order.rows === summary.sample_rows && index.length === Math.ceil(order.rows / 8) * 12, 'Page index length');
  ensure(hashes.length === order.rows * 16, 'Title digest count');
  const seen = new Uint8Array(order.rows);
  const block = {start: 0, rows: order.rows, label: 'OpenAlex', language: 'und'};
  let offset = 0, checkedRows = 0, unknownYear = 0, maximumTextUnits = 0, maximumTitleUnits = 0;
  const begin = performance.now();
  for (let page = 0; page < index.length / 12; page++) {
    const stored = Number(index.readBigUInt64LE(page * 12));
    const length = index.readUInt32LE(page * 12 + 8);
    ensure(stored === offset && length > 0 && stored + length <= data.length, 'Range bounds/contiguity');
    const bytes = data.buffer.slice(data.byteOffset + stored, data.byteOffset + stored + length);
    const records = await decodeTextPage(bytes, signal);
    ensure(Array.isArray(records) && records.length === Math.min(8, order.rows - page * 8), 'Record count');
    ensure(records.every(r => Array.isArray(r) && r.length === 8), 'Title-only record8 required');
    const samples = mapPage(records, block, page);
    for (let j = 0; j < samples.length; j++) {
      const dense = page * 8 + j, selected = order.get(dense), sample = samples[j];
      ensure(selected < order.rows && seen[selected] === 0, 'Sample permutation');
      seen[selected] = 1;
      ensure(sample.id === `row:${dense}`, 'Dense pack identity');
      ensure(sample.source.documentId === `W${ids.get(selected).toString()}`, 'W-ID join');
      ensure(sample.source.row === sources.get(selected), 'Source-row join');
      ensure(sample.source.url === `https://openalex.org/${sample.source.documentId}`, 'Source link');
      ensure(sample.source.documentIdKind === 'original' && sample.source.offsetUnit === 'chunk', 'Source identity semantics');
      ensure(mapRows.get(selected) < 125130657, 'Pinned map-row bounds');
      const hash = crypto.createHash('sha256').update(sample.text, 'utf8').digest().subarray(0, 16);
      ensure(hash.equals(hashes.subarray(dense * 16, (dense + 1) * 16)), 'Title digest');
      unknownYear += records[j][6] === '' ? 1 : 0;
      maximumTextUnits = Math.max(maximumTextUnits, sample.text.length);
      maximumTitleUnits = Math.max(maximumTitleUnits, sample.title.length);
      checkedRows++;
    }
    offset += length;
  }
  ensure(offset === data.length && checkedRows === order.rows && seen.every(v => v === 1), 'Complete file/sample coverage');
  reports.push({order:name, pages:index.length/12, rows:checkedRows, unknown_year_records:unknownYear,
    maximum_text_UTF16_units:maximumTextUnits, maximum_preview_title_UTF16_units:maximumTitleUnits,
    seconds:(performance.now()-begin)/1000, all_browser_decoder_and_record_checks_passed:true,
    all_identity_and_title_digest_checks_passed:true, page_data_bytes:data.length, index_bytes:index.length});
}
const report = {status:'passed',utc:new Date().toISOString(),seconds:(performance.now()-started)/1000,
  checks:reports,unknown_year_empty_string_fixture_passed:true,original_null_suffix_rejected:true,
  actual_browser_decoder_and_mapper_extracted:true,browser_source_sha256:digest(source),types_source_sha256:digest(types),
  extracted_module_sha256:digest(moduleSource),typescript:ts.version,node:process.version,
  script_sha256:digest(fs.readFileSync(new URL(import.meta.url))),
  scope:'Actual browser decodeTextPage, record mapper and validSample executed in Node Web APIs; all sampled pages/records/IDs/hashes. No HTTP-range, rendering, geometry, final coordinate package or browser navigation claim.'};
fs.writeFileSync(path.join(output,'browser-validation.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
process.stdout.write(JSON.stringify({status:report.status,orders:reports.length,records:reports.reduce((s,r)=>s+r.rows,0),seconds:report.seconds})+'\n');
