import 'dotenv/config';
import express from 'express';
import multer from 'multer';\nimport cors from 'cors';
import OpenAI from 'openai';

const app = express();
const upload = multer({storage: multer.memoryStorage(), limits:{fileSize:12*1024*1024}});
const client = new OpenAI({apiKey: process.env.OPENAI_API_KEY});
const allowedOrigins = (process.env.CORS_ORIGIN || '').split(',').map(s=>s.trim()).filter(Boolean);
app.use(cors({origin:(origin,cb)=>{
  if (!origin || allowedOrigins.length===0 || allowedOrigins.includes(origin)) return cb(null,true);
  return cb(new Error('Origin not allowed by CORS'));
}}));
app.use(express.static('public'));

app.post('/api/analyze', upload.single('image'), async (req,res) => {
  try {
    if (!process.env.OPENAI_API_KEY) return res.status(503).json({error:'AI service is not configured. Add OPENAI_API_KEY to the server environment.'});
    if (!req.file) return res.status(400).json({error:'Please upload a photo.'});
    if (!req.file.mimetype.startsWith('image/')) return res.status(400).json({error:'The uploaded file must be an image.'});
    const mime = req.file.mimetype;
    const dataUrl = `data:${mime};base64,${req.file.buffer.toString('base64')}`;
    const prompt = `You are a careful laundry assistant. Inspect this photo and identify every individually visible sock. Return only valid JSON with this exact schema:
{"socks":[{"id":"S1","label":"short description","box":[x,y,width,height]}],"pairs":[{"sock_a":"S1","sock_b":"S2","confidence":0.0,"reason":"brief visual explanation"}],"unmatched":["S3"]}.
Bounding boxes must be normalized 0..1 relative to image width/height, with x,y as top-left and width,height. Include only socks, not shoes or other garments. Do not invent hidden socks. Pair only socks that plausibly belong together based on overall design, colour, pattern, logo and length. Confidence is 0..1. Each sock may appear in at most one pair. If uncertain, put the sock in unmatched. Use IDs S1, S2, etc. If none are visible, return empty arrays.`;
    const response = await client.chat.completions.create({
      model: process.env.OPENAI_MODEL || 'gpt-4o-mini',
      response_format: {type:'json_object'},
      messages: [{role:'user', content:[
        {type:'text', text:prompt},
        {type:'image_url', image_url:{url:dataUrl, detail:'high'}}
      ]}],
      max_tokens: 1800
    });
    const raw = response.choices?.[0]?.message?.content || '{}';
    const result = JSON.parse(raw);
    if (!Array.isArray(result.socks) || !Array.isArray(result.pairs) || !Array.isArray(result.unmatched)) throw new Error('AI returned an unexpected result.');
    result.socks = result.socks.filter(s => s && typeof s.id==='string' && Array.isArray(s.box) && s.box.length===4 && s.box.every(n=>Number.isFinite(n)));
    result.pairs = result.pairs.filter(p => result.socks.some(s=>s.id===p.sock_a) && result.socks.some(s=>s.id===p.sock_b) && p.sock_a!==p.sock_b);
    result.unmatched = result.unmatched.filter(id=>result.socks.some(s=>s.id===id));
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({error:'Could not analyse this photo. Please try a clearer image.'});
  }
});

const port = process.env.PORT || 3000;
app.listen(port, ()=>console.log(`SockMatch AI running on port ${port}`));
