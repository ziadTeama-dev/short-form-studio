/* Pure source-time edit operations shared by the browser UI and Node tests. */
(function exposeTimelineLogic(root) {
  "use strict";
  const EPS = 0.0001;
  function clamp(value, min, max) { return Math.max(min, Math.min(max, value)); }
  function copyRanges(ranges) { return (ranges || []).map(r => ({ start:Number(r.start), end:Number(r.end) })); }
  function equalRanges(a,b) {
    return JSON.stringify(copyRanges(a).map(r=>[+r.start.toFixed(4),+r.end.toFixed(4)])) ===
      JSON.stringify(copyRanges(b).map(r=>[+r.start.toFixed(4),+r.end.toFixed(4)]));
  }
  function trimRange(ranges, index, mode, deltaSeconds, clipStart, clipEnd, minPiece=0.25) {
    const next=copyRanges(ranges);
    if(!Number.isInteger(index)||index<0||index>=next.length) throw new RangeError("Piece index is outside the timeline.");
    const current=next[index], duration=current.end-current.start;
    const others=next.filter((_,i)=>i!==index).sort((a,b)=>a.start-b.start);
    const previous=others.filter(r=>r.end<=current.start+EPS);
    const following=others.filter(r=>r.start>=current.end-EPS);
    const priorEnd=previous.length?previous[previous.length-1].end:Number(clipStart);
    const nextStart=following.length?following[0].start:Number(clipEnd);
    const delta=Number(deltaSeconds)||0;
    if(mode==="start") {
      current.start=clamp(current.start+delta,priorEnd,current.end-minPiece);
    } else if(mode==="end") {
      current.end=clamp(current.end+delta,current.start+minPiece,nextStart);
    } else if(mode==="move") {
      const minStart=priorEnd, maxStart=nextStart-duration;
      current.start=clamp(current.start+delta,minStart,maxStart);
      current.end=current.start+duration;
    } else {
      throw new TypeError("Unsupported timeline drag mode.");
    }
    current.start=+current.start.toFixed(4); current.end=+current.end.toFixed(4);
    return next;
  }
  function reorderRanges(ranges, fromIndex, targetIndex) {
    const next=copyRanges(ranges);
    if(!Number.isInteger(fromIndex)||fromIndex<0||fromIndex>=next.length) throw new RangeError("Source piece index is outside the timeline.");
    if(!Number.isFinite(Number(targetIndex))) throw new TypeError("Target order index must be numeric.");
    const [piece]=next.splice(fromIndex,1);
    const target=clamp(Math.round(Number(targetIndex)),0,next.length);
    next.splice(target,0,piece);
    return next;
  }
  function mapOutputTimeToSource(ranges, outputTime) {
    const items=copyRanges(ranges);
    if(!items.length) return null;
    const durations=items.map(r=>r.end-r.start);
    if(durations.some(d=>!Number.isFinite(d)||d<=0)) return null;
    const total=durations.reduce((a,b)=>a+b,0);
    if(!(Number.isFinite(total)&&total>0)) return null;
    const t=clamp(Number(outputTime)||0,0,total);
    let cursor=0;
    for(let i=0;i<items.length;i++) {
      const r=items[i], duration=durations[i], next=cursor+duration;
      // At a hard cut, the exact boundary belongs to the following piece.
      if(t<next-EPS || i===items.length-1) {
        const local=clamp(t-cursor,0,duration);
        return {sourceTime:r.start+local,outputTime:t,pieceIndex:i,pieceOutputStart:cursor,pieceOutputEnd:next};
      }
      cursor=next;
    }
    return null;
  }
  function mapSourceTimeToOutput(ranges, sourceTime) {
    const items=copyRanges(ranges);
    const t=Number(sourceTime);
    if(!Number.isFinite(t)) return null;
    const starts=[];
    let total=0;
    items.forEach(r=>{starts.push(total);total+=r.end-r.start;});
    // Start-inclusive/end-exclusive matching gives the right side of an exact
    // source boundary priority when two retained pieces are adjacent.
    for(let i=0;i<items.length;i++) {
      const r=items[i], duration=r.end-r.start;
      if(t>=r.start-EPS && t<r.end-EPS) {
        const local=clamp(t-r.start,0,duration), cursor=starts[i];
        return {sourceTime:t,outputTime:cursor+local,pieceIndex:i,pieceOutputStart:cursor,pieceOutputEnd:cursor+duration};
      }
    }
    // Preserve seeking to the final frame/endpoint of a kept piece when the
    // timestamp is not the start of another retained interval.
    for(let i=items.length-1;i>=0;i--) {
      const r=items[i], duration=r.end-r.start;
      if(Math.abs(t-r.end)<=EPS) {
        const cursor=starts[i];
        return {sourceTime:t,outputTime:cursor+duration,pieceIndex:i,pieceOutputStart:cursor,pieceOutputEnd:cursor+duration};
      }
    }
    return null;
  }
  const api={copyRanges,equalRanges,trimRange,reorderRanges,mapOutputTimeToSource,mapSourceTimeToOutput};
  root.ShortFormTimelineLogic=api;
  if(typeof module!=="undefined"&&module.exports) module.exports=api;
})(typeof globalThis!=="undefined"?globalThis:this);
