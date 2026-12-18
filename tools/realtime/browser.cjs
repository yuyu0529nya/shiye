// Test only the isolated disposable copy with its own interaction database.
const {chromium} = require(require.resolve("playwright", {paths: [process.cwd()]}));
const assert = require("node:assert/strict");
async function test() {
  if (process.env.SHIYE_DISPOSABLE_QA !== "1") throw Error("Disposable QA only");
  const base = "http://127.0.0.1:18958";
  const browser = await chromium.launch({channel: "chrome",headless: true,args:["--no-proxy-server"]});
  try {
    const page = await browser.newPage({viewport:{width:1380,height:1060}});
    page.setDefaultTimeout(12000);
    await page.route("**/*",r=>r.request().url().startsWith(base+"/")?r.continue():r.abort());
    const wait = path => page.waitForResponse(r=>r.url().startsWith(base+path) && r.status()===200);
    await page.goto(base+"/",{waitUntil:"domcontentloaded"});
    await page.locator("#login-user").fill("15128");
    const feed = wait("/api/feed?");
    await page.locator("button[type=submit]").first().click();
    const first=(await (await feed).json()).feed;
    assert.equal(first.experiment.name,"rec-realtime-preview-v1");
    const click = wait("/api/behavior/click?");
    const evt = page.waitForResponse(r=>r.url().endsWith("/api/experiment/events") &&
      r.status()===200 && r.request().postDataJSON().some(x=>x.kind==="click"));
    await page.locator("button.note-entry").first().click();
    await Promise.all([click,evt,page.waitForURL("**/detail?**")]);
    await page.goBack();
    const refresh=wait("/api/feed?");
    await page.locator(".batch-button").click();
    const second=(await (await refresh).json()).feed;
    assert.equal(second.experiment.status,"updated");
    assert.ok(second.items[10].stage_ranks.recall>2976);
    assert.ok(!second.items.some(x=>x.note_idx===first.items[0].note_idx));
    await page.locator("article.card").nth(10).waitFor();
    console.log("PASS Chrome login → note → signed click → return → refresh → fresh candidate at #11");
  } finally {
    await browser.close();
  }
}
test().catch(e=>{console.error(e.message);process.exitCode=1;});
