// Run the linked unit, or supply a standalone code (e.g. G01).
const {chromium} = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")
const single = process.argv[2]
const codes = ["G01","G02","G03"]
const results = ["69.882%","28.191%","1.3833"]
const prefix = single || "GROUPS"
const modes = {G01:["dates","split"],G02:["share","cutoff"],G03:["area","time","risk"]}
const answers = {dates:.291322,split:.19842386,share:.28846154,cutoff:.0385401}
async function main() {
  const browser = await chromium.launch({channel:"chrome", headless:true})
  const page = await browser.newPage({viewport:{width:1330,height:940}})
  const errors = []
  const shots = new Set()
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => {if(r.status()>=400) errors.push(r.url())})
  page.setDefaultTimeout(14000)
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
    if([1330,390].includes(width) && !shots.has(code+width)) {
      shots.add(code+width)
      await page.mouse.move(2,2)
      await page.evaluate(()=>window.scrollTo(0,0))
      await page.screenshot({path:"output/"+prefix+"-"+code+"-"+width+".png",animations:"disabled"})
    }
  }
  try {
    await fs.mkdir("output",{recursive:true})
    if(single) assert(codes.includes(single))
    const port = single ? 8880+Number(single.slice(1)) : 8886
    await page.goto(process.env[prefix+"_URL"] || "http://127.0.0.1:"+port+"/")
    for(let i=1;i<=3;i++) {
      const code=codes[i-1]
      if(single && single!==code) continue
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      assert((await page.title()).startsWith(code))
      assert.equal(await page.locator(".unit-nav").count(),single?0:1)
      if(!single) assert((await page.innerText(".unit-nav")).includes(i+" of 3"))
      await page.waitForFunction(()=>parseFloat(document.querySelector(".irs-handle").style.left)>0)
      for(const width of [1330,1024,820,600,390,320]) await checkWidth(width,code)
      await page.setViewportSize({width:1330,height:940})
      // Bootstrap ignores dismissal while the entrance transition is active.
      await page.evaluate(()=>document.addEventListener("shown.bs.modal",
        event=>event.target.setAttribute("data-ready","yes"), {once:true}))
      await click("notes")
      await page.locator(".modal[data-ready=yes]").filter({hasText:"Synthetic accounts"}).waitFor()
      await page.getByText("Back to the experiment").click()
      await page.locator(".modal-backdrop").waitFor({state:"detached"})
      await page.locator(".modal").waitFor({state:"hidden"})
      const books = "notebooks/validation/"
      const name = (await fs.readdir(books)).find(f=>f.startsWith(code.toLowerCase()+"_"))
      assert.equal(await download("notebook"),await fs.readFile(books+name,"utf8"))
      if (code==="G03"){
        for (const id of ["g04","g05"]){
          const file=(await fs.readdir(books)).find(f=>f.startsWith(id+"_"))
          assert.equal(await download("book_"+id),await fs.readFile(books+file,"utf8"))
        }
      }
      const names = new Set()
      for(const view of modes[code]){
        await page.locator('#mode input[value="'+view+'"]').check({force:true})
        await page.locator("#"+(code==="G03"?"area":view)).waitFor({state:"attached"})
        await page.waitForFunction(v=>document.querySelector("#current").innerText===v,
          {dates:"5",split:"1",share:"60",cutoff:"2",area:"37",time:"37",risk:"37"}[view])
        await checkWidth(320,code)
        await checkWidth(1330,code)
        const before = await page.innerText("#current")
        await page.locator("#more:enabled").waitFor()
        await click("more")
        await page.waitForFunction(old=>document.querySelector("#current").innerText!==old,before)
        await click("less")
        await page.waitForFunction(old=>document.querySelector("#current").innerText===old,before)
        const rows=(await download("ledger_csv")).trim().split(/\r?\n/).slice(1)
        assert.equal(rows.filter(row=>row.endsWith(",1")).length,1)
        names.add(rows[0].split(",")[0])
        assert.equal(rows[0].split(",")[0],view)
        if(code==="G03") {
          assert.equal(await page.locator("#estimate,#check,#feedback,#answer,#advance,#problem,#reveal").count(),0)
          assert(!/exercise|quiz|worked solution|defend your|check calculation/i.test(await page.innerText("body")))
          await page.locator("#commentary").filter({hasText:"Open direction"}).waitFor()
          await page.locator("#chart_title").filter({hasText:view==="area"?"0.50":"0.08"}).waitFor()
          assert.equal(rows[0].split(",")[1],view==="area"?"50":"8")
          if(view==="area"){
            await page.locator("#commentary").filter({hasText:"3.746"}).waitFor()
            for(let h=48;h>=8;h-=2){
              await click("earlier")
              await page.waitForFunction(t=>document.querySelector("#review_value").innerText===String(t),h)
            }
            await page.locator("#commentary").filter({hasText:"10.000"}).waitFor()
            await page.locator("#earlier:disabled").waitFor()
          }
          continue
        }
        const answer=answers[view]
        await page.fill("#estimate","NaN")
        await click("check")
        await page.locator("#feedback .retry").filter({hasText:"finite"}).waitFor()
        await page.fill("#estimate","-987")
        await click("check")
        await page.locator("#feedback .retry").filter({hasText:"Try again"}).waitFor()
        await page.fill("#estimate",String(answer))
        await click("check")
        await page.locator("#feedback .success").filter({hasText:"Correct"}).waitFor()
        await page.locator("#feedback summary").click()
        await page.locator("#feedback details[open] p").waitFor()
        await checkWidth(320,code)
        await checkWidth(1330,code)
        await click("more")
        await page.locator("#feedback .success").waitFor({state:"detached"})
        await click("reveal")
        await page.locator("#feedback .success").filter({hasText:"Solution"}).waitFor()
        await click("advance")
        await page.locator("#feedback .success").waitFor({state:"detached"})
      }
      assert.equal(names.size,modes[code].length)
      await click("reset")
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      console.log(code,"passed")
      if(!single && i<3) await page.getByText(codes[i]+" →").click()
    }
    if(!single){
      await page.getByText("← G02").click()
      await page.locator("#caption").filter({hasText:results[1]}).waitFor()
      await page.locator(".unit-nav summary").click()
      await page.locator('.unit-index a[href="../g01/"]').click()
      await page.locator("#caption").filter({hasText:results[0]}).waitFor()
    }
    assert.deepEqual(errors,[])
  } catch(e) {
    console.error((await page.innerText("body")).slice(0,1600),errors)
    throw e
  } finally { await browser.close() }
}
main().catch(e=>{console.error(e);process.exitCode=1})
