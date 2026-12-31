// Start the standalone F05 lesson, then run node scripts/check_f05_browser.cjs.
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
      await page.mouse.move(5,5)
      await page.locator('.adjust .irs-handle[style*="left"]:visible').waitFor()
      await page.evaluate(() => window.scrollTo(0,0))
      await page.screenshot({path: "output/f05-" + name + ".png", animations: "disabled"})
    }
    await fs.mkdir("output", {recursive: true})
    await page.goto(process.env.F05_URL || "http://127.0.0.1:8736/")
    const mode = async (id, title) => {
      await page.locator("#mode input[value=" + id + "] + span").click()
      await has("#chart_title", title)
    }
    const change = async (id, value) => {
      await page.click("#" + id)
      await has("#current", value)
    }
    const csv = async () => (await download("ledger_csv")).trim().split("\n").slice(1)
      .map(row => row.split(",").map(Number))
    await has("#meaning", "€2,000 − €1,000")
    assert.equal(await page.locator("html").getAttribute("lang"), "en")
    assert.equal(await page.locator("#check").isEnabled(), false)
    const notebook = JSON.parse(await download("notebook"))
    assert.match(notebook.cells[0].source[0], /F05/)
    const fixed = await csv()
    assert.deepEqual(fixed, [[1,1,1,3000,1000,2000,2000,0,2000,0,0],
                             [2,2,1,2000,1000,1000,3000,-1000,2000,0,1],
                             [3,4,2,500,2000,-1500,1500,500,2000,0,0]])
    await page.waitForFunction(() => {
      const handle = document.querySelector("#step").parentElement.querySelector(".irs-handle")
      return parseFloat(handle.style.left) > 25
    })
    await shot("desktop")
    await page.click("#notes")
    await has(".modal-body","strict crossing")
    await page.getByText("Back to the experiment").click()
    await change("less","1 of 3")
    await page.locator("#less:disabled").waitFor()
    await has("#caption","reserve reaches zero")
    await change("more","2 of 3")
    await change("more","3 of 3")
    await page.locator("#more:disabled").waitFor()
    await has("#caption","Year 4")
    await has("#meaning","−€1,500")
    await page.locator(".plot:visible .inspect").nth(2).focus()
    await has(".plot:visible .math:visible","Year 4.000")
    await has(".plot:visible .math:visible","Claim 3 · €1,500")
    await choose("pay")
    await has(".retry","Two years")
    await page.click("#reset")
    await has("#current","2 of 3")
    await choose("drop")
    await has(".success","Correct")
    await page.click("#compare")
    await has("#answer-label","smallest opening")
    await has("#caption","First crossing at claim 2")
    await has("#current","€2,000")
    assert.equal(await page.locator("#answer input:checked").count(),0)
    await change("less","€1,750")
    await has("#caption","First crossing at claim 1")
    for (const v of ["€2,000","€2,250","€2,500","€2,750","€3,000"]) await change("more",v)
    await has("#caption","No ruin through year 5")
    await has("#caption","lowest reserve is €0")
    await shot("capital")
    assert.deepEqual((await csv()).map(r=>[r[6],r[7],r[10]]),
        [[2000,1000,0],[3000,0,0],[1500,1500,0]])
    await choose("peak")
    await has(".success","exactly zero")
    await page.click("#compare")
    await has("#caption","0.956")
    await has("#answer-label","between two")
    await has("#sample","105")
    const sample = await csv()
    assert.equal(sample.length,5)
    assert.equal(sample.find(r => r[10])[0],2)
    assert.equal(sample[3][6].toFixed(2), "2270.87")
    await shot("simulation")
    await change("more","€2,250")
    await has("#caption","First crossing at claim 4")
    const moved = await csv()
    assert.deepEqual(moved.map(r=>r.slice(0,7)), sample.map(r=>r.slice(0,7)))
    assert.equal(moved.find(r=>r[10])[0],4)
    await change("more","€2,500")
    await has("#caption","No ruin through year 5")
    await page.click("#draw")
    await has("#sample","106")
    await has("#meaning","2 claims")
    await has("#caption","highest net loss is €0")
    await choose("market")
    await has(".success","Investment losses")
    await page.click("#reset")
    await has("#current","2 of 3")
    await mode("sim","Net loss")
    await has("#caption","0.956")
    assert.deepEqual(await csv(),sample)
    for (const width of [1024,820,600,390,320]) {
      await page.setViewportSize({width,height:844})
      for (const [id,label] of [["step","Inspect claim"],["capital","Opening capital"],["sim","Opening capital"]]) {
        await mode(id,"Net loss")
        await has("#control",label)
        await has("#caption", {step:"Claim 2 · Year 2", capital:"claim 2 in year 2", sim:"0.956"}[id])
        await page.locator(".plot:visible").waitFor()
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
          document.querySelector("#ledger table").scrollWidth <= document.querySelector(".ledger").clientWidth))
        if (width === 390) await shot("mobile-"+id)
      }
    }
    assert.deepEqual(await page.locator(".shiny-output-error:visible").allTextContents(),[])
    assert.deepEqual(errors,[])
    console.log("F05 passed. Paired plots, strict crossings, quizzes, redraw, reset, phone layout and downloads.")
  } finally {
    await browser.close()
  }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
