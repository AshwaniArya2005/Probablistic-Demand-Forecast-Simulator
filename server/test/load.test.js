const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');

// runs scripts/load.js against a fake pg Pool and a fake quantiles.csv, returns the parameters of the quantiles INSERT
function loadQuantiles(t, csv) {
  return new Promise((resolve) => {
    let inserted = null;
    class Pool {
      async query(sql, params) { if (sql.startsWith('INSERT INTO quantiles')) inserted = params; }
      async end() { resolve(inserted); }
    }
    const pg = require.resolve('pg');
    require.cache[pg] = { id: pg, filename: pg, loaded: true, exports: { Pool } };
    const { readFileSync, existsSync } = fs;
    t.mock.method(fs, 'readFileSync', (p, ...rest) => (String(p).endsWith('quantiles.csv') ? csv : readFileSync(p, ...rest)));
    t.mock.method(fs, 'existsSync', (p) => (String(p).endsWith('features.csv') ? false : existsSync(p)));
    t.mock.method(console, 'log', () => {});
    process.env.DATABASE_URL = 'postgres://u:p@localhost:5432/test';
    process.argv.push('--quantiles');
    t.after(() => { process.argv.pop(); delete process.env.DATABASE_URL; delete require.cache[pg]; });
    const script = require.resolve('../scripts/load.js');
    delete require.cache[script];
    require(script);
  });
}

const lines = [
  'series,review_date,horizon,q10,q50,q80,q90,q95,q99,zero_run',
  'A,2016-01-03,10,1,2,3,4,5,6,True',
  'B,2016-01-03,10,1,2,3,4,5,6,False',
  'C,2016-01-03,10,1,2,3,4,5,6,True',
  'D,2016-01-03,10,1,2,3,4,5,6,False',
];

for (const [name, eol] of [['LF', '\n'], ['CRLF', '\r\n']]) {
  test(`the loader reads the zero_run flag (last column) from a ${name} file`, async (t) => {
    const params = await loadQuantiles(t, lines.join(eol) + eol);
    assert.deepStrictEqual([9, 19, 29, 39].map((i) => params[i]), [true, false, true, false]);
  });
}
