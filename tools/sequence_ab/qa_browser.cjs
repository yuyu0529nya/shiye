// Run only through a tunnel to the disposable QA listener with its own SQLite copies.
const { chromium } = require(require.resolve('playwright', {paths: [process.cwd()]}));
const assert = require('node:assert/strict');

async function check() {
  if (process.env.SHIYE_DISPOSABLE_QA !== '1') throw Error('Disposable QA only');
  const base = 'http://127.0.0.1:18958';
  const browser = await chromium.launch({channel: 'chrome', headless: true, args: ['--no-proxy-server']});
  try {
    const tested = new Set();
    for (let i = 0; i < 20 && tested.size !== 2; i++) {
      const context = await browser.newContext({ viewport: {width: 1380, height: 1000} });
      const page = await context.newPage();
      page.setDefaultTimeout(15000);
      await page.route('**/*', route => route.request().url().startsWith(base+'/') ?
        route.continue() : route.abort());
      const event = kind => page.waitForResponse(r =>
        r.url() === base + '/api/experiment/events' && r.status() === 200 &&
        r.request().postDataJSON().some(x => x.kind === kind));
      await page.goto(base + '/', {waitUntil:'domcontentloaded'});
      await page.locator('#login-user').fill('15128');
      const request = page.waitForResponse(r => r.url().includes('/api/feed?') && r.status() === 200);
      const shown = event('impression');
      await page.locator('button[type=submit]').first().click();
      const {feed} = await (await request).json();
      const exp = feed.experiment;
      assert.equal(exp.name, 'rec-sequence-mild-v1');
      assert.equal(exp.served, exp.assigned);
      const first = page.locator('article.card button.note-entry').first();
      await first.scrollIntoViewIfNeeded();
      await shown;
      const clicked = event('click');
      await first.click();
      const submitted = (await clicked).request().postDataJSON();
      assert.equal(submitted[0].token, feed.items[0].experiment_token);
      await page.waitForURL('**/detail?**');
      console.log('PASS browser login, visible impression, signed click, detail', exp.served);
      tested.add(exp.served);
      await context.close();
    }
    assert.equal(tested.size, 2);
  } finally {
    await browser.close();
  }
}
check().catch(error => {console.error(error.message); process.exitCode = 1;});
