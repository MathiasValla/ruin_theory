// Run the linked unit, or supply a standalone code (e.g. U02).
const {chromium} = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")
const single = process.argv[2]
const answers = ["bcd","bcd","baa","cbd","bca"]
const results = ["25.000%","8.192%","43.905%","10,397","3,000"]
const prefix = single || "ULTIMATE"
async function main() {
  const browser = await chromium.launch({channel:"chrome", headless:true})
  const page = await browser.newPage({viewport:{width:1330,height:940}})
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => {if(r.status()>=400) errors.push(r.url())})
  page.setDefaultTimeout(7500)
  const click = id => page.click("#"+id)
  const download = async id => {
    await page.locator("#"+id+"[href]").waitFor()
    const [file] = await Promise.all([page.waitForEvent("download"), click(id)])
    return fs.readFile(await file.path(),"utf8")
  }
  async function checkWidth(width,code) {
    await page.setViewportSize({width,height:940})
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
       !document.querySelector(".shiny-output-error")),code+" at "+width)
    if([1330,390].includes(width)) {
      await page.mouse.move(2,2)
      await page.evaluate(()=>window.scrollTo(0,0))
      await page.screenshot({path:"output/"+prefix+"-"+code+"-"+width+".png",animations:"disabled"})
    }
  }
  try {
    await fs.mkdir("output",{recursive:true})
    if(single) assert(/^U0[1-5]$/.test(single))
    const port = single ? 8742+Number(single[2]) : 8748
    await page.goto(process.env[prefix+"_URL"] || "http://127.0.0.1:"+port+"/")
    for(let i=1;i<=5;i++) {
      const code="U0"+i
      if(single && single!==code) continue
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      assert((await page.title()).startsWith(code))
      assert.equal(await page.locator(".unit-nav").count(),single?0:1)
      if(!single) assert((await page.innerText(".unit-nav")).includes(i+" of 5"))
      await page.waitForFunction(()=>parseFloat(document.querySelector(".irs-handle").style.left)>0)
      for(const width of [1330,1024,820,600,390,320]) await checkWidth(width,code)
      await page.setViewportSize({width:1330,height:940})
      // Bootstrap ignores dismissal while the entrance transition is active.
      await page.evaluate(()=>document.addEventListener("shown.bs.modal",
        event=>event.target.setAttribute("data-ready","yes"), {once:true}))
      await click("notes")
      await page.locator(".modal[data-ready=yes]").filter({hasText:"Lefèvre"}).waitFor()
      await page.getByText("Back to the experiment").click()
      await page.locator(".modal-backdrop").waitFor({state:"detached"})
      await page.locator(".modal").waitFor({state:"hidden"})
      assert(JSON.parse(await download("notebook")).cells[0].source[0].startsWith("# "+code))
      if (code === "U05") {
        if (!single) await page.locator('a[href="#practicals"]').click()
        for (const name of ["u06_geometric_sum", "u07_simulating_ultimate_ruin"]) {
          const content = await download(name.slice(0,3))
          assert.equal(content, await fs.readFile("notebooks/validation/"+name+".ipynb","utf8"))
        }
      }
      const names = new Set()
      for(const answer of answers[i-1]){
        const before = await page.innerText("#current")
        await click("more")
        await page.waitForFunction(old=>document.querySelector("#current").innerText!==old,before)
        await click("less")
        await page.waitForFunction(old=>document.querySelector("#current").innerText===old,before)
        const rows=(await download("ledger_csv")).trim().split(/\r?\n/).slice(1)
        assert.equal(rows.filter(row=>row.endsWith(",1")).length,1)
        names.add(rows[0].split(",")[0])
        await page.check('#answer input[value="'+answer+'"]')
        await click("check")
        await page.locator("#feedback .success").waitFor()
        await click("compare")
        await page.locator("#compare").waitFor({state:"hidden"})
      }
      assert.equal(names.size,3)
      await click("reset")
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      console.log(code,"passed")
      if(!single && i<5) await page.getByText("U0"+(i+1)+" →").click()
    }
    if(!single){
      await page.getByText("← U04").click()
      await page.locator("#caption").filter({hasText:"10,397"}).waitFor()
      await page.locator("summary").click()
      await page.locator('.unit-index a[href="../u01/"]').click()
      await page.locator("#caption").filter({hasText:"25.000%"}).waitFor()
    }
    assert.deepEqual(errors,[])
  } catch(e) {
    console.error((await page.innerText("body")).slice(0,1600),errors)
    throw e
  } finally { await browser.close() }
}
main().catch(e=>{console.error(e);process.exitCode=1})
