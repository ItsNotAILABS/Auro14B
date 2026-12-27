// User-approved, one-record encrypted vault local to this browser origin.
// No remote calls or background model training.
const te=new TextEncoder(),td=new TextDecoder(),KEY='auro-native-evidence-v1',aad=te.encode(KEY);
const b64=a=>btoa(String.fromCharCode(...a)),unb64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function key(pass,salt,usage){if(typeof pass!=='string'||pass.length<12)throw Error('Use a passphrase of at least 12 characters');return crypto.subtle.deriveKey({name:'PBKDF2',salt,iterations:310000,hash:'SHA-256'},await crypto.subtle.importKey('raw',te.encode(pass),'PBKDF2',false,['deriveKey']),{name:'AES-GCM',length:256},false,[usage])}
export async function lockNote(note,pass){
 if(typeof note!=='string'||!note.trim()||te.encode(note).length>2048)throw Error('Local note must be 1–2048 UTF-8 bytes');
 const salt=crypto.getRandomValues(new Uint8Array(16)),iv=crypto.getRandomValues(new Uint8Array(12)),cipher=new Uint8Array(await crypto.subtle.encrypt({name:'AES-GCM',iv,additionalData:aad},await key(pass,salt,'encrypt'),te.encode(JSON.stringify({schema:'auro.browser-evidence.v1',note,approved:true}))));
 return {schema:KEY,salt:b64(salt),iv:b64(iv),cipher:b64(cipher)}
}
export async function unlockNote(record,pass){
 if(record?.schema!==KEY||typeof record.cipher!=='string'||record.cipher.length>5000)throw Error('Invalid encrypted note');
 const salt=unb64(record.salt),iv=unb64(record.iv);if(salt.length!==16||iv.length!==12)throw Error('Invalid vault parameters');
 const plaintext=await crypto.subtle.decrypt({name:'AES-GCM',iv,additionalData:aad},await key(pass,salt,'decrypt'),unb64(record.cipher));const v=JSON.parse(td.decode(plaintext));
 if(v.schema!=='auro.browser-evidence.v1'||v.approved!==true||typeof v.note!=='string')throw Error('Invalid note record');return v.note
}
export async function saveNote(storage,note,pass){storage.setItem(KEY,JSON.stringify(await lockNote(note,pass)))}
export async function readNote(storage,pass){const raw=storage.getItem(KEY);if(!raw)throw Error('No saved local note');return unlockNote(JSON.parse(raw),pass)}
export function forgetNote(storage){storage.removeItem(KEY)}
