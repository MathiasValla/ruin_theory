// Start the standalone F02 lesson, then run node scripts/check_f02_browser.cjs.
const { chromium } = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")

async function main() {
  const browser = await chromium.launch({ channel: "chrome", headless: true })
  try {
    const page = await browser.newPage({viewport: {width: 1330, height: 900}})
    const errors = []
    page.on("pageerror", e => errors.push(e.message))
    page.on("response", r => { if (r.status() >= 400) errors.push(r.url()) })
    page.setDefaultTimeout(7500)
    const has = (sel, text) => page.locator(sel).filter({hasText: text}).first().waitFor()
    const download = async id => {
      const file = page.waitForEvent("download")
      await page.click("#" + id)
      return fs.readFile(await (await file).path(), "utf8")
    }
    const choose = async value => {
      await page.check('#answer input[value="' + value + '"]')
      await page.click("#check")
      await page.locator("#feedback .result").waitFor()
    }
    const shot = async name => {
      await page.evaluate(() => window.scrollTo(0,0))
      await page.screenshot({path: "output/f02-" + name + ".png", animations: "disabled"})
    }
    await fs.mkdir("output", {recursive: true})
    await page.goto(process.env.F02_URL || "http://127.0.0.1:8733/")
    await has("#caption", "11 observed")
    assert.equal(await page.locator("html").getAttribute("lang"), "en")
    assert.equal(await page.locator("#ledger tbody tr").count(), 11)
    assert.equal(await page.locator("#check").isEnabled(), false)
    const series = page.locator(".plot:visible .year-number")
    assert.deepEqual(await series.allTextContents(),
                     ["3 claims", "0 claims", "4 claims", "1 claim", "3 claims"])
    await shot("desktop")
    await page.locator(".plot:visible .inspect").nth(1).focus()
    await has(".plot:visible .amounts", "3 − 3 = 0")
    const notebook = JSON.parse(await download("notebook"))
    assert.match(notebook.cells[0].source[0], /F02/)
    const arrivals = await download("ledger_csv")
    assert.equal(arrivals.trim().split("\n").length, 12)
    await page.click("#notes")
    await has(".modal-body","A year with no claims")
    await page.getByText("Back to the experiment").click()
    await choose("one_plus")
    await has(".retry", "at least one")
    await page.click("#compare")
    await has("#current", "1 / year")
    await has("#gap", "12 months")
    assert.equal(await page.locator("#answer input:checked").count(), 0)
    await choose("none")
    await has(".success", "36.8%")
    await page.click("#reset")
    await has("#gap", "6 months")
    await choose("none")
    await has(".success", "13.5%")
    await page.getByText("10,000 years", {exact:true}).click()
    await has("#caption", "1.991")
    await has("#ledger", "13.93%")
    assert.equal(await page.locator("#ledger tbody tr").count(), 9)
    const sample = (await download("ledger_csv")).trim().split("\n")
    assert.equal(sample.length, 10001)
    assert.equal(sample.filter(s => s.endsWith(",0")).length, 1393)
    await page.click("#draw")
    await has("#sample", "114")
    await page.click("#reset")
    await has("#sample", "113")
    await has("#caption", "11 observed")
    assert.equal(await download("ledger_csv"), arrivals)
    for (const width of [1024, 820, 600, 390, 320]) {
      await page.setViewportSize({width,height:844})
      await page.locator(".plot:visible").waitFor()
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
      if (width === 390) {
        await shot("mobile")
        await page.getByText("10,000 years", {exact:true}).click()
        await has("#ledger", "13.93%")
        await page.locator(".plot:visible .inspect").first().focus()
        await has(".plot:visible .amounts","13.93% vs 13.53%")
        await page.getByText("One record", {exact:true}).click()
      }
    }
    for (const rate of [1.5, 1, 0.5]) {
      await page.click("#less")
      await has("#current", rate + " / year")
    }
    for (let seed = 114; seed <= 120; seed++) {
      await page.click("#draw")
      await has("#sample", String(seed))
    }
    await has("#ledger", "No arrivals")
    assert.equal(await page.locator(".plot:visible .event").count(), 0)
    assert.deepEqual(await page.locator(".shiny-output-error:visible").allTextContents(), [])
    assert.deepEqual(errors, [])
    console.log("F02 passed. Both charts, quiz, empty path, reset, phone layout and downloads.")
  } finally {
    await browser.close()
  }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
