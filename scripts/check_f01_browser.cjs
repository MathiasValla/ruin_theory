// Optional browser regression. Start F01 first, then run node scripts/check_f01_browser.cjs.
const { chromium } = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")

async function main() {
  const browser = await chromium.launch({channel: "chrome", headless: true})
  try {
    const page = await browser.newPage({viewport: {width: 1330, height: 900}})
    const errors = []
    page.on("pageerror", e => errors.push(e.message))
    page.on("response", r => { if (r.status() >= 400) errors.push(r.url()) })
    page.setDefaultTimeout(7500)
    const show = selector => page.locator(selector).first().waitFor({state: "visible"})
    const has = (selector, phrase) => page.locator(selector).filter({hasText: phrase}).first().waitFor()
    const download = async id => {
      const file = page.waitForEvent("download")
      await page.click("#" + id)
      return fs.readFile(await (await file).path(), "utf8")
    }
    const check = async value => {
      await page.check('#answer input[value="' + value + '"]')
      await page.click("#check")
      await show("#feedback .result")
    }
    const screenshot = async file => {
      await page.evaluate(() => window.scrollTo(0,0))
      await page.screenshot({path:"output/" + file + ".png", fullPage:true, animations:"disabled"})
    }
    await fs.mkdir("output", {recursive: true})
    await page.goto(process.env.F01_URL || "http://127.0.0.1:8732/")
    await show(".plot:visible .lock")
    await has("#current", "€2,000")
    assert.equal(await page.locator("html").getAttribute("lang"), "en")
    assert.equal(await page.locator("#check").isEnabled(), false)
    assert.equal(await page.locator("#ledger tbody tr").count(), 3)
    const sliderAligned = await page.locator(".adjust").evaluate(node => {
      const middle = s => {
        const r = node.querySelector(s).getBoundingClientRect()
        return r.top + r.height / 2
      }
      return [".irs-bar", ".irs-handle"].every(s => Math.abs(middle(s) - middle(".irs-line")) < 2)
    })
    assert(sliderAligned)
    await screenshot("f01-desktop")
    const middleClaim = page.locator(".plot:visible .inspect").nth(1)
    await middleClaim.focus()
    await has(".plot:visible .amounts", "€1,000 − €2,000 = −€1,000")
    await middleClaim.blur()
    const notebook = JSON.parse(await download("notebook"))
    assert.match(notebook.cells[0].source[0], /F01/)
    assert.match(await download("ledger_csv"), /2000,1000,2,1000,2000,-1000/)
    await page.click("#notes")
    await has(".modal-body", "First passage")
    await page.getByText("Back to the path").click()
    await check("2")
    await has(".result.success", "Year 1 leaves €0")
    await has(".plot:visible .finish", "€1,500")
    await page.click("#compare")
    await has("#current", "€3,000")
    await show(".plot:visible .lock")
    assert.equal(await page.locator("#answer input:checked").count(), 0)
    await check("none")
    await has(".result.success", "lowest reserve is €0")
    await has(".plot:visible .finish", "€2,500")
    await page.click("#less")
    await has("#current", "€2,750")
    await check("4")
    await has(".result.retry", "Year 2")
    await page.click("#more")
    await has("#current", "€3,000")
    await page.click("#reset")
    await has("#current", "€2,000")
    await page.getByText("Step by step", {exact:true}).click()
    await show("#ledger .empty")
    assert.equal(await page.locator("#ledger_csv").isVisible(), false)
    await page.click("#advance")
    await has("#instruction", "Claim 2 of 3")
    assert.equal((await download("ledger_csv")).trim().split("\n").length, 2)
    await page.click("#previous")
    await show("#ledger .empty")
    for(let i=1;i<=3;i++) {
      await page.click("#advance")
      await show("#ledger tbody tr:nth-child("+i+")")
      assert.equal(await page.locator(".plot:visible .drop").count(), i)
    }
    await check("1")
    await has("#feedback", "Look again")
    await page.click("#reset")
    await show("#mode input[value=all]:checked + span")
    await show(".plot:visible .lock")
    for(const width of [1024, 820, 600, 390, 320]) {
      await page.setViewportSize({width,height:844})
      await show(".plot:visible")
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
      if (width === 390) {
        await screenshot("f01-mobile")
        await check("2")
        await has(".result", "Correct.")
      }
    }
    assert.deepEqual(await page.locator(".shiny-output-error:visible").allTextContents(), [])
    assert.deepEqual(errors, [])
    console.log("F01 passed on desktop and mobile, including predictions, replay and downloads.")
  } finally {
    await browser.close()
  }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
