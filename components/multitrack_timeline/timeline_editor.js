(() => {
  "use strict";
  const svg = document.getElementById("timeline");
  const statusEl = document.getElementById("status");
  const previewShell = document.getElementById("preview-shell");
  const previewVideo = document.getElementById("preview-video");
  const previewClock = document.getElementById("preview-clock");
  const previewCaption = document.getElementById("preview-caption");
  const previewNote = document.getElementById("preview-note");
  const NS = "http://www.w3.org/2000/svg";
  const H = 260, LEFT = 118, RIGHT = 985, PLOT_W = RIGHT - LEFT;
  const TRACKS = { video:{y:48,h:40}, audio:{y:101,h:37}, captions:{y:148,h:38}, output:{y:207,h:30} };
  const COLORS = ["#7867ff", "#5e98f7", "#bd78e8", "#45bca5", "#f49a68", "#e6779b", "#9caa57", "#5cb5d3"];
  let args = null, drag = null, selectedIndex = 0, lastValue = null, outputLayout = [];
  let sourcePlayhead = null, outputPlayhead = null, loadedPreviewUrl = "", suppressClickUntil = 0;

  function node(tag, attributes = {}, text = null) {
    const n = document.createElementNS(NS, tag);
    Object.entries(attributes).forEach(([k,v]) => n.setAttribute(k, String(v)));
    if (text !== null) n.textContent = String(text);
    return n;
  }
  function add(tag, attrs, text) { const n=node(tag,attrs,text); svg.appendChild(n); return n; }
  function timeX(t) { return LEFT + ((t - args.clip_start) / (args.clip_end - args.clip_start)) * PLOT_W; }
  function clamp(v,lo,hi) { return Math.max(lo,Math.min(hi,v)); }
  function fmt(t) { const n=Math.max(0,Number(t)||0); return `${Math.floor(n/60)}:${String(Math.floor(n%60)).padStart(2,"0")}.${String(Math.floor((n%1)*10))}`; }
  function setStatus(message, error=false) { statusEl.textContent=message; statusEl.classList.toggle("error",!!error); }
  function normalizeRanges(ranges) { return (ranges||[]).map(r=>({start:Number(r.start),end:Number(r.end)})); }
  const logic = window.ShortFormTimelineLogic;
  function equalRanges(a,b) { return logic.equalRanges(a,b); }
  function rect(x,y,w,h,fill,attrs={}) { return add("rect",{x,y,width:Math.max(0,w),height:h,fill,...attrs}); }
  function label(x,y,text,attrs={}) { return add("text",{x,y,...attrs},text); }
  function title(parent,text) { const n=node("title",{},text); parent.appendChild(n); }

  function currentPreviewMapping() {
    if (!args || !previewVideo || !Number.isFinite(Number(previewVideo.currentTime))) return null;
    return logic.mapOutputTimeToSource(args.ranges, Number(previewVideo.currentTime));
  }
  function updatePlayhead() {
    if (!args || !sourcePlayhead || !outputPlayhead) return;
    const ranges = normalizeRanges(args.ranges);
    const mapping = currentPreviewMapping();
    if (!mapping || !ranges.length || !args.preview_url) {
      sourcePlayhead.setAttribute("visibility", "hidden");
      outputPlayhead.setAttribute("visibility", "hidden");
      return;
    }
    const sourceX = timeX(mapping.sourceTime);
    sourcePlayhead.setAttribute("x1", sourceX);
    sourcePlayhead.setAttribute("x2", sourceX);
    sourcePlayhead.setAttribute("visibility", "visible");
    const total = ranges.reduce((sum, r) => sum + Math.max(0, r.end - r.start), 0);
    const outX = LEFT + (total > 0 ? clamp(mapping.outputTime / total, 0, 1) : 0) * PLOT_W;
    outputPlayhead.setAttribute("x1", outX);
    outputPlayhead.setAttribute("x2", outX);
    outputPlayhead.setAttribute("visibility", "visible");
    if (previewClock) previewClock.textContent = `Output ${fmt(mapping.outputTime)} → Source ${fmt(mapping.sourceTime)} · Piece ${mapping.pieceIndex + 1}`;
    if (previewCaption) {
      const cue = (args.captions || []).find(item => {
        const start = Number(item.start), end = Number(item.end);
        return Number.isFinite(start) && Number.isFinite(end) && mapping.sourceTime >= start && mapping.sourceTime < end;
      });
      previewCaption.textContent = cue ? String(cue.text || "").trim() : "No caption at this source time.";
    }
  }
  function syncPreview(incoming) {
    const url = typeof incoming.preview_url === "string" ? incoming.preview_url : "";
    const signature = String(incoming.preview_signature || "");
    if (url && (url !== loadedPreviewUrl || previewVideo.dataset.previewSignature !== signature)) {
      try { previewVideo.pause(); } catch (_) { /* browser may not have initialized media yet */ }
      previewVideo.removeAttribute("src");
      previewVideo.load();
      previewVideo.src = url;
      loadedPreviewUrl = url;
      previewVideo.dataset.previewSignature = signature;
      previewShell.hidden = false;
      if (previewNote) previewNote.textContent = "Low-resolution review proxy · rebuilt after each timeline edit. Final export uses the full-resolution source.";
    } else if (!url) {
      if (loadedPreviewUrl) {
        try { previewVideo.pause(); } catch (_) { /* ignore */ }
        previewVideo.removeAttribute("src");
        previewVideo.load();
      }
      loadedPreviewUrl = "";
      previewShell.hidden = true;
    }
    updatePlayhead();
  }
  function seekFromTimeline(event) {
    if (!args || !args.preview_url || !loadedPreviewUrl || Date.now() < suppressClickUntil) return;
    if (!previewVideo || previewVideo.readyState < 1) return;
    const point = svg.createSVGPoint(); point.x = event.clientX; point.y = event.clientY;
    const p = point.matrixTransform(svg.getScreenCTM().inverse());
    if (p.x < LEFT || p.x > RIGHT) return;
    const ranges = normalizeRanges(args.ranges);
    if (!ranges.length) return;
    let outputTime = null;
    if (p.y >= 207 && p.y <= 239) {
      const total = ranges.reduce((sum, r) => sum + Math.max(0, r.end - r.start), 0);
      outputTime = clamp((p.x - LEFT) / PLOT_W, 0, 1) * total;
    } else if (p.y >= 48 && p.y <= 186) {
      const sourceTime = Number(args.clip_start) + ((p.x - LEFT) / PLOT_W) * (Number(args.clip_end) - Number(args.clip_start));
      const mapped = logic.mapSourceTimeToOutput(ranges, sourceTime);
      if (!mapped) {
        setStatus(`Source ${fmt(sourceTime)} is removed from the current edit; choose a kept segment to seek.`, true);
        return;
      }
      outputTime = mapped.outputTime;
    } else return;
    const duration = Number.isFinite(Number(previewVideo.duration)) ? Number(previewVideo.duration) : Infinity;
    previewVideo.currentTime = clamp(outputTime, 0, duration);
    updatePlayhead();
    setStatus(`Preview seeked to output ${fmt(outputTime)}. Playback and playheads are synchronized.`);
  }

  function draw() {
    if (!args) return;
    svg.replaceChildren(); outputLayout=[];
    const start=Number(args.clip_start), end=Number(args.clip_end), duration=end-start;
    if (!(Number.isFinite(start)&&Number.isFinite(end)&&duration>0)) {
      label(18,35,"Invalid source interval",{fill:"#ffb2af"}); return;
    }
    // Source ruler and faint vertical guides.
    for(let i=0;i<=8;i++) {
      const x=LEFT+PLOT_W*i/8, t=start+duration*i/8;
      add("line",{x1:x,y1:31,x2:x,y2:242,stroke:"#302d43","stroke-width":1,"stroke-dasharray":i===0||i===8?"0":"3 5"});
      label(x,19,fmt(t),{"text-anchor":i===0?"start":i===8?"end":"middle",class:"axis-label"});
    }
    label(8,TRACKS.video.y+24,"Video",{class:"track-label"});
    label(8,TRACKS.audio.y+22,"Audio",{class:"track-label"});
    label(8,TRACKS.captions.y+22,"Captions",{class:"track-label"});
    label(8,TRACKS.output.y+20,"Output order",{class:"track-label"});
    Object.values(TRACKS).forEach(track=>rect(LEFT,track.y,PLOT_W,track.h,"#211f30",{rx:5,stroke:"#343148","stroke-width":.6}));

    const ranges=normalizeRanges(args.ranges);
    // Candidate video lane: gray background means removed/not selected; colored blocks are retained.
    rect(LEFT,TRACKS.video.y,PLOT_W,TRACKS.video.h,"#373447",{rx:5});
    ranges.forEach((r,i)=>{
      const x=timeX(r.start), w=(r.end-r.start)/duration*PLOT_W;
      const g=add("g",{"data-piece":i,"data-mode":"move"});
      const main=node("rect",{x,y:TRACKS.video.y+3,width:Math.max(1,w),height:TRACKS.video.h-6,rx:4,fill:COLORS[i%COLORS.length],class:"range",stroke:i===selectedIndex?"#fff":"rgba(255,255,255,.3)","stroke-width":i===selectedIndex?2:1});
      main.setAttribute("data-piece",i); main.setAttribute("data-mode","move"); g.appendChild(main);
      const leftHandle=node("rect",{x:x-3,y:TRACKS.video.y+2,width:7,height:TRACKS.video.h-4,rx:2,class:"handle","data-piece":i,"data-mode":"start"});
      const rightHandle=node("rect",{x:x+w-4,y:TRACKS.video.y+2,width:7,height:TRACKS.video.h-4,rx:2,class:"handle","data-piece":i,"data-mode":"end"});
      g.appendChild(leftHandle); g.appendChild(rightHandle);
      const labelNode=node("text",{x:x+w/2,y:TRACKS.video.y+24,"text-anchor":"middle",class:"piece-label"},`P${i+1}`); g.appendChild(labelNode);
      title(g,`Piece ${i+1}: ${r.start.toFixed(2)}–${r.end.toFixed(2)} seconds · drag edges to trim`);
      svg.appendChild(g);
    });

    // Relative RMS waveform, aligned to source timestamps.
    const audioY=TRACKS.audio.y, audioH=TRACKS.audio.h;
    (args.waveform||[]).forEach(point=>{
      const t=Number(point.source_time), amp=clamp(Number(point.relative_rms)||0,0,1);
      if(t<start||t>end) return;
      const x=timeX(t), binW=Math.max(1,PLOT_W/Math.max(1,(args.waveform||[]).length));
      const barH=Math.max(1,amp*(audioH-5));
      const kept=ranges.some(r=>t>=r.start&&t<=r.end);
      rect(x,audioY+audioH-2-barH,Math.min(binW+0.5,RIGHT-x),barH,kept?"#52d6b3":"#625e72",{rx:1,opacity:kept ? 0.9 : 0.36});
    });
    if(!(args.waveform||[]).length) label(LEFT+8,audioY+23,"Waveform unavailable / silent source",{fill:"#77728d","font-size":11});

    // Caption cues line up with the same source axis. Dimming means the current edit omits the cue.
    (args.captions||[]).slice(0,90).forEach(cue=>{
      const cs=Number(cue.start), ce=Number(cue.end);
      if(!(Number.isFinite(cs)&&Number.isFinite(ce)&&ce>cs)) return;
      const x=timeX(Math.max(start,cs)), right=timeX(Math.min(end,ce)), w=Math.max(2,right-x);
      const kept=ranges.some(r=>ce>r.start&&cs<r.end);
      const chip=add("rect",{x,y:TRACKS.captions.y+4,width:Math.max(2,w),height:TRACKS.captions.h-8,rx:3,class:"caption-chip",opacity:kept ? 0.96 : 0.22,stroke:kept?"#523f20":"#817b92","stroke-dasharray":kept?"0":"2 2"});
      title(chip,`${fmt(cs)}–${fmt(ce)} · ${cue.text||"(empty caption)"}${kept?"":" · omitted by current edit"}`);
      if(w>30) {
        const tx=add("text",{x:x+3,y:TRACKS.captions.y+22,class:"caption-text"},String(cue.text||"").slice(0,Math.max(3,Math.floor(w/6))));
        title(tx,String(cue.text||""));
      }
    });

    // Output sequence is a separate axis based on retained durations; drag a block to reorder.
    const total=ranges.reduce((sum,r)=>sum+Math.max(0,r.end-r.start),0);
    let cursor=LEFT;
    ranges.forEach((r,i)=>{
      const w=total>0?(r.end-r.start)/total*PLOT_W:0;
      outputLayout.push({index:i,x:cursor,width:w,center:cursor+w/2});
      const g=add("g",{"data-output-index":i});
      const rectNode=node("rect",{x:cursor+1,y:TRACKS.output.y+2,width:Math.max(1,w-2),height:TRACKS.output.h-4,rx:4,fill:COLORS[i%COLORS.length],class:"output-item","data-output-index":i});
      g.appendChild(rectNode);
      if(w>27) g.appendChild(node("text",{x:cursor+w/2,y:TRACKS.output.y+20,"text-anchor":"middle",class:"piece-label"},`P${i+1}`));
      title(g,`Output piece ${i+1}, source ${r.start.toFixed(2)}–${r.end.toFixed(2)} seconds. Drag to reorder.`);
      svg.appendChild(g); cursor+=w;
    });
    if(!ranges.length) label(LEFT+8,TRACKS.output.y+20,"No retained pieces",{fill:"#ffb2af","font-size":11});
    sourcePlayhead = node("line",{id:"source-playhead",x1:LEFT,x2:LEFT,y1:28,y2:190,class:"playhead-source",visibility:"hidden"});
    outputPlayhead = node("line",{id:"output-playhead",x1:LEFT,x2:LEFT,y1:TRACKS.output.y-3,y2:TRACKS.output.y+TRACKS.output.h+3,class:"playhead-output",visibility:"hidden"});
    svg.appendChild(sourcePlayhead); svg.appendChild(outputPlayhead);
    updatePlayhead();
  }

  function commit(nextRanges, action) {
    if(!args || equalRanges(nextRanges,args.ranges)) { draw(); return; }
    lastValue={revision:Number(args.revision)||0, action, ranges:nextRanges.map(r=>({start:+Number(r.start).toFixed(4),end:+Number(r.end).toFixed(4)}))};
    window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:setComponentValue",value:lastValue},"*");
    setStatus(action==="reorder"?"Output order updated. The parent editor will validate and save it.":"Trim updated. The parent editor will validate and save it.");
  }
  function startDrag(event) {
    const target=event.target.closest("[data-piece][data-mode], [data-output-index]");
    if(!target||!args) return;
    event.preventDefault();
    if(loadedPreviewUrl && previewVideo && !previewVideo.paused) {
      previewVideo.pause();
      if(previewNote) previewNote.textContent = "Preview paused while you edit. Rebuild the synchronized preview after the timeline change is committed.";
    }
    try { if (event.pointerId !== undefined && svg.setPointerCapture) svg.setPointerCapture(event.pointerId); } catch (_) { /* capture is a convenience; window listeners remain the fallback */ }
    const point=svg.createSVGPoint(); point.x=event.clientX; point.y=event.clientY;
    const p=point.matrixTransform(svg.getScreenCTM().inverse());
    if(target.hasAttribute("data-output-index")) {
      const index=Number(target.getAttribute("data-output-index"));
      drag={type:"order",index,startX:p.x,startY:p.y,initialRanges:normalizeRanges(args.ranges),changed:false};
      return;
    }
    const index=Number(target.getAttribute("data-piece")), mode=target.getAttribute("data-mode");
    if(!Number.isInteger(index)||!args.ranges[index]) return;
    selectedIndex=index;
    drag={type:"range",index,mode,startX:p.x,startY:p.y,initialRanges:normalizeRanges(args.ranges),changed:false};
    draw();
  }
  function moveDrag(event) {
    if(!drag||!args) return;
    const point=svg.createSVGPoint(); point.x=event.clientX; point.y=event.clientY;
    const p=point.matrixTransform(svg.getScreenCTM().inverse());
    if(drag.type==="range") {
      const idx=drag.index;
      const delta=(p.x-drag.startX)*(args.clip_end-args.clip_start)/PLOT_W;
      let ranges;
      try {
        ranges=logic.trimRange(drag.initialRanges,idx,drag.mode,delta,args.clip_start,args.clip_end,.25);
      } catch (error) {
        setStatus(error.message||"This edit is not valid.",true); return;
      }
      drag.previewRanges=ranges; drag.changed=!equalRanges(ranges,drag.initialRanges);
      drawWithRanges(ranges);
      setStatus(`Piece ${idx+1}: ${ranges[idx].start.toFixed(2)}–${ranges[idx].end.toFixed(2)}s · release to apply.`);
    } else {
      drag.changed=Math.abs(p.x-drag.startX)>5 || Math.abs(p.y-drag.startY)>5;
      setStatus("Release the block in the Output order lane to change sequence.");
    }
  }
  function drawWithRanges(ranges) {
    const old=args.ranges; args.ranges=ranges; draw(); args.ranges=old;
  }
  function finishDrag(event) {
    if(!drag||!args) return;
    const previous=drag; drag=null;
    const point=svg.createSVGPoint(); point.x=event.clientX; point.y=event.clientY;
    const p=point.matrixTransform(svg.getScreenCTM().inverse());
    if(previous.type==="range") {
      const next=previous.previewRanges||previous.initialRanges;
      if(previous.changed) {
        suppressClickUntil = Date.now() + 350;
        drawWithRanges(next);
        commit(next,"trim");
      } else {
        suppressClickUntil = 0;
        draw();
        setStatus("No timeline change was made; click-to-seek remains available.");
      }
      return;
    }
    if(!previous.changed) { suppressClickUntil = 0; draw(); return; }
    suppressClickUntil = Date.now() + 350;
    if(p.y<TRACKS.output.y-7 || p.y>TRACKS.output.y+TRACKS.output.h+8) { draw(); return; }
    const original=previous.initialRanges.map(r=>({...r}));
    const centers=outputLayout;
    if(!centers.length) return;
    const target=centers.reduce((best,item)=>Math.abs(item.center-p.x)<Math.abs(best.center-p.x)?item:best,centers[0]).index;
    const next=logic.reorderRanges(original,previous.index,target);
    if(!equalRanges(next,original)) {
      drawWithRanges(next);
      commit(next,"reorder");
    } else {
      draw();
    }
  }
  svg.addEventListener("pointerdown",startDrag);
  svg.addEventListener("click",seekFromTimeline);
  previewVideo.addEventListener("timeupdate",updatePlayhead);
  previewVideo.addEventListener("seeked",updatePlayhead);
  previewVideo.addEventListener("loadedmetadata",updatePlayhead);
  previewVideo.addEventListener("durationchange",updatePlayhead);
  window.addEventListener("pointermove",moveDrag);
  window.addEventListener("pointerup",finishDrag);
  window.addEventListener("pointercancel",()=>{if(drag){drag=null;draw();setStatus("Edit cancelled.");}});

  window.addEventListener("message", event => {
    const data=event.data;
    if(!data||data.isStreamlitMessage!==true) return;
    if(data.type==="streamlit:render") {
      const incoming=data.args||{};
      const prevRevision=args?Number(args.revision):-1;
      args={...incoming,ranges:normalizeRanges(incoming.ranges)};
      if(prevRevision!==Number(args.revision)) {
        selectedIndex=0;
        suppressClickUntil=0;
      }
      syncPreview(args);
      draw();
      window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:setFrameHeight",height:H+(previewShell.hidden?45:405)},"*");
    }
  });
  window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:componentReady",apiVersion:1},"*");
  window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:setFrameHeight",height:H+(previewShell.hidden?45:405)},"*");
})();
