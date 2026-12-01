import { NextRequest, NextResponse } from "next/server";
const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8100";
const allowed = new Set(["status", "memories", "conversations", "chat", "memory", "audio", "vision", "web"]);
function target(parts:string[]){if(!parts.length||!allowed.has(parts[0]))return null;if(parts[0]==="conversations"&&parts.length>1&&!/^[0-9a-f-]{36}$/i.test(parts[1]))return null;return `${BACKEND_URL}/${parts.join("/")}`}
async function proxy(req:NextRequest, {params}:{params:Promise<{path:string[]}>}){const {path}=await params;const url=target(path);if(!url)return NextResponse.json({detail:"Ruta no permitida"},{status:404});if(req.method==="GET"&&path[0]==="conversations"&&path.length===2){const backend=`${BACKEND_URL}/conversations/${path[1]}/messages`;return forward(req,backend)}return forward(req,url)}
async function forward(req:NextRequest,url:string){try{const controller=new AbortController();const timeout=req.method==="POST"&&(url.endsWith("/chat")||url.endsWith("/vision/describe")||url.endsWith("/audio/transcribe"))?240000:120000;const timer=setTimeout(()=>controller.abort(),timeout);const headers=new Headers(req.headers);headers.delete("host");const response=await fetch(url,{method:req.method,headers,body:req.method==="GET"?undefined:await req.arrayBuffer(),cache:"no-store",signal:controller.signal});clearTimeout(timer);const data=await response.arrayBuffer();return new NextResponse(data,{status:response.status,headers:{"Content-Type":response.headers.get("Content-Type")||"application/json","X-Local-Processing":"true"}})}catch{return NextResponse.json({detail:"Backend no disponible"},{status:503})}}
export const GET=proxy;export const POST=proxy;


