# Free voice job for the channel videos (runs on GitHub Actions, CPU).
# A request file voice/requests/<name>.txt holds:
#   engine: xtts | f5 | chatterbox | edge | orpheus | elevenlabs   (first line; several comma-separated)
#   speaker: <XTTS studio speaker>   (xtts only, optional; default "Damien Black")
#   refs: default, george, bm_lewis ...   (chatterbox: reference voices from voice/ref/<name>.wav; 'default' = built-in voice)
#   voices: en-US-AndrewMultilingualNeural, ...   (edge: Microsoft voice names; orpheus: tara, leah, jess, leo, dan, mia, zac, zoe)
#   refs: turbo   (chatterbox: Chatterbox-Turbo's own voice)
#   voices: George, Brian, ...   (elevenlabs: voice names from the account, or voice ids)   speed: 1.0 (elevenlabs, 0.7-1.2)
#   model: eleven_multilingual_v2 (default) or an expressive model (eleven_v3...)   context: yes (elevenlabs: neighbouring lines as context)
#   words: yes (elevenlabs: also writes <id>.words.json, when every word is spoken)
#   line moods (elevenlabs): 01|{hook} text   with hook, fact, build, wow, fun
#   exaggeration: 0.5   (chatterbox: expressiveness 0.25-1.0)
#   cfg: 0.5   (chatterbox: lower = slower, more deliberate pacing; 0.3 is calm)
#   01|First spoken line
#   02|Second spoken line
# Output: voice/out/<name>/<engine>/<id>.wav (24 kHz mono). The daily run downloads them and trims/normalises.
# ElevenLabs credits: every elevenlabs run writes voice/status.json (credits left, reset date, characters used per
#   channel in this billing cycle) so the daily runs can check the credits BEFORE asking for a narration.
#   The channel is the request name up to the first "-" (trivia-2026-11-12-gutenberg -> trivia).
#   Optional voice/budget.json, e.g. {"ibtyt": 4000, "whatif": 3000, "trivia": 3000}: characters each channel may use
#   per billing cycle; a channel over its budget is refused (its video falls back to George). No file = no budgets.
# python voice/gen.py --cleanup removes dated requests (<channel>-YYYY-MM-DD-<slug>) and their output after two days.
# Licences: XTTS-v2 (Coqui Public Model License) and the F5-TTS pretrained model (CC BY-NC) are NON-COMMERCIAL:
# only for channels that are not monetized. Chatterbox (Resemble AI) is MIT: free also for commercial use.
# Edge voices use Microsoft's online read-aloud service via edge-tts (unofficial, no key).
import glob, os, subprocess, sys

def parse(path):
    meta, lines = {}, []
    for ln in open(path, encoding='utf-8'):
        ln = ln.strip()
        if not ln:
            continue
        if '|' in ln:
            i, t = ln.split('|', 1)
            lines.append((i.strip(), t.strip()))
        elif ':' in ln:
            k, v = ln.split(':', 1)
            meta[k.strip().lower()] = v.strip()
    return meta, lines

xtts = None
def run_xtts(lines, outdir, speaker):
    global xtts
    from TTS.api import TTS
    if xtts is None:
        xtts = TTS('tts_models/multilingual/multi-dataset/xtts_v2')
    for i, t in lines:
        xtts.tts_to_file(text=t, speaker=speaker, language='en', file_path=os.path.join(outdir, f'{i}.wav'))

def run_f5(lines, outdir):
    ref = 'voice/ref/george.wav'
    ref_text = open('voice/ref/george.txt', encoding='utf-8').read().strip()
    for i, t in lines:
        subprocess.run(['f5-tts_infer-cli', '--model', 'F5TTS_v1_Base', '--ref_audio', ref, '--ref_text', ref_text,
                        '--gen_text', t, '--output_dir', outdir, '--output_file', f'{i}.wav', '--remove_silence'], check=True)

cb = None
cbt = None
asr = None
orph = None
def words(t):
    import re
    from num2words import num2words
    t = re.sub(r'(\d+(?:\.\d+)?)', lambda m: ' ' + num2words(float(m.group(1)) if '.' in m.group(1) else int(m.group(1))) + ' ', t.lower().replace(',', ''))
    return re.sub(r"[^a-z' ]+", ' ', t.replace('-', ' ')).split()

def heard_score(path, text):
    # Transcribe the take and compare it with the script, so stumbles, slurs and skipped words are caught.
    global asr
    import difflib
    from faster_whisper import WhisperModel
    if asr is None:
        asr = WhisperModel('base.en', device='cpu', compute_type='int8')
    segs, _ = asr.transcribe(path, beam_size=5, language='en')
    heard = ' '.join(s.text for s in segs)
    return difflib.SequenceMatcher(None, words(text), words(heard)).ratio(), heard

def run_chatterbox(lines, outdir, ref, exag, cfg=0.5):
    global cb
    import shutil, torchaudio
    from chatterbox.tts import ChatterboxTTS
    if ref == 'turbo':
        global cbt
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        if cbt is None:
            cbt = ChatterboxTurboTTS.from_pretrained(device='cpu')
        model, prompt = cbt, None
    else:
        if cb is None:
            cb = ChatterboxTTS.from_pretrained(device='cpu')
        model, prompt = cb, (None if ref == 'default' else f'voice/ref/{ref}.wav')
    report = []
    for i, t in lines:
        best = (-1, None, '')
        for attempt in range(4):   # up to 4 takes, keep the clearest one
            tmp = os.path.join(outdir, f'{i}.take{attempt}.wav')
            if model is cb:
                wav = model.generate(t, audio_prompt_path=prompt, exaggeration=exag, cfg_weight=cfg)
            else:
                wav = model.generate(t, audio_prompt_path=prompt) if prompt else model.generate(t)
            torchaudio.save(tmp, wav, model.sr)
            try:
                score, heard = heard_score(tmp, t)
            except Exception as e:
                score, heard = 0.0, 'check failed: ' + repr(e)
            print(f'  {i} take {attempt + 1}: {score:.2f}  heard: {heard.strip()}', flush=True)
            if score > best[0]:
                best = (score, tmp, heard)
            if score >= 0.92:
                break
        shutil.copy(best[1], os.path.join(outdir, f'{i}.wav'))
        for f in glob.glob(os.path.join(outdir, f'{i}.take*.wav')):
            os.remove(f)
        report.append(f'{i}|{best[0]:.2f}|{best[2].strip()}')
    open(os.path.join(outdir, 'check.txt'), 'w', encoding='utf-8').write('\n'.join(report) + '\n')

def run_orpheus(lines, outdir, voice):
    # Orpheus 3B (Apache 2.0), quantized GGUF on CPU via orpheus-cpp; voices: tara, leah, jess, leo, dan, mia, zac, zoe
    global orph
    import numpy as np, soundfile as sf
    from orpheus_cpp import OrpheusCpp
    if orph is None:
        orph = OrpheusCpp(verbose=False, lang='en')
    for i, t in lines:
        sr, samples = orph.tts(t, options={'voice_id': voice})
        a = np.asarray(samples).squeeze()
        if a.dtype != np.float32:
            a = a.astype(np.float32) / 32768.0
        sf.write(os.path.join(outdir, f'{i}.wav'), a, sr)

STATUS = 'voice/status.json'
CURRENT = ''   # name of the request being generated
def channel_of(name):
    return name.split('-')[0]

def load_json(path, default):
    import json
    try:
        return json.load(open(path, encoding='utf-8'))
    except Exception:
        return default

def save_status(left, limit, reset, spent=0):
    # Never holds anything secret: only counts and dates.
    import json, time
    st = load_json(STATUS, {})
    used = st.get('used', {}) if st.get('reset_unix') == reset else {}
    if spent:
        ch = channel_of(CURRENT)
        used[ch] = int(used.get(ch, 0)) + spent
    st = {'left': left, 'limit': limit, 'reset_unix': reset, 'checked_at': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
          'used': used, 'budgets': load_json('voice/budget.json', {})}
    json.dump(st, open(STATUS, 'w', encoding='utf-8'), indent=1)
    return st

el_voices = None
def run_elevenlabs(lines, outdir, voice, speed, model='eleven_multilingual_v2', context=False, timed=False):
    expressive = not model.startswith(('eleven_multilingual', 'eleven_turbo', 'eleven_flash', 'eleven_monolingual'))
    # ElevenLabs (paid service; free plan = non-commercial, credit "elevenlabs.io"). The key comes ONLY from the
    # GitHub secret ELEVENLABS_API_KEY; it is never printed or written anywhere.
    global el_voices
    import json, urllib.error, urllib.request
    key = os.environ.get('ELEVENLABS_API_KEY', '').strip()
    if not key:
        raise RuntimeError('ELEVENLABS_API_KEY secret is not set in the repo')
    def call(url, body=None):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers={'xi-api-key': key, 'Content-Type': 'application/json', 'Accept': '*/*'})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    if el_voices is None:
        data = json.loads(call('https://api.elevenlabs.io/v1/voices'))
        el_voices = {v['name']: v['voice_id'] for v in data.get('voices', [])}
        print('available voices:', ', '.join(sorted(el_voices)), flush=True)
    need = sum(len(strip_mood(t)[1]) + 12 for _, t in lines)
    left = limit = reset = None
    try:
        sub = json.loads(call('https://api.elevenlabs.io/v1/user/subscription'))
        limit = int(sub.get('character_limit', 0))
        left = limit - int(sub.get('character_count', 0))
        reset = int(sub.get('next_character_count_reset_unix') or 0)
        print(f'credits left: {left}, this request needs about {need}', flush=True)
        st = save_status(left, limit, reset)
        if left < need + 20:
            raise RuntimeError(f'not enough ElevenLabs credits ({left} left, {need} needed)')
        ch = channel_of(CURRENT)
        budget = st['budgets'].get(ch)
        if budget is not None and int(st['used'].get(ch, 0)) + need > int(budget):
            raise RuntimeError(f'channel {ch} is over its ElevenLabs budget ({st["used"].get(ch, 0)} used of {budget}, {need} needed)')
    except urllib.error.HTTPError as e:
        print('credit check not allowed for this key (HTTP', e.code, '), trying anyway', flush=True)
    vid = el_voices.get(voice) or next((i for n, i in el_voices.items() if n.lower().split(' ')[0] == voice.lower()), None) or voice
    try:
        models = [m.get('model_id') for m in json.loads(call('https://api.elevenlabs.io/v1/models'))]
        print('models:', ', '.join(models), flush=True)
    except Exception as e:
        print('model list not available:', type(e).__name__, flush=True)
    clean = [(i, strip_mood(t)[1]) for i, t in lines]
    for n, (i, t) in enumerate(lines):
        mood, text = strip_mood(t)
        if expressive:
            # v3-style models: the delivery is written into the text as an audio tag; stability 0.5 = "natural"
            tag = EL_TAGS.get(mood, '')
            body = {'text': (tag + ' ' + text).strip(), 'model_id': model, 'voice_settings': {'stability': 0.5, 'similarity_boost': 0.75, 'speed': speed}}
        else:
            st, sty = EL_MOODS.get(mood, (0.5, 0.0)) if mood else (0.5, 0.0)
            body = {'text': text, 'model_id': model, 'voice_settings': {'stability': st, 'similarity_boost': 0.75, 'style': sty, 'use_speaker_boost': True, 'speed': speed}}
            if context:
                # the neighbouring lines, so each line is spoken as part of one story (intonation flows across lines)
                prev = ' '.join(x for _, x in clean[max(0, n - 2):n])
                nxt = ' '.join(x for _, x in clean[n + 1:n + 2])
                if prev: body['previous_text'] = prev
                if nxt: body['next_text'] = nxt
        mp3 = os.path.join(outdir, f'{i}.mp3')
        try:
            r = None
            if timed:
                # the same audio plus when every character is spoken: {id}.words.json = [[word, start s, end s], ...]
                import base64
                try:
                    r = json.loads(call(f'https://api.elevenlabs.io/v1/text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128', body))
                except urllib.error.HTTPError as e:
                    print('no timed audio (HTTP', e.code, '), using the plain endpoint', flush=True)
            if r:
                open(mp3, 'wb').write(base64.b64decode(r['audio_base64']))
                try:
                    json.dump(words_of(r['alignment']), open(os.path.join(outdir, f'{i}.words.json'), 'w'))
                except Exception as e:
                    print('no word times for', i, repr(e), flush=True)
            else:
                open(mp3, 'wb').write(call(f'https://api.elevenlabs.io/v1/text-to-speech/{vid}?output_format=mp3_44100_128', body))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f'ElevenLabs HTTP {e.code}: {e.read()[:300]!r}')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp3, '-ar', '44100', '-ac', '1', os.path.join(outdir, f'{i}.wav')], check=True)
        os.remove(mp3)
    if left is not None:
        spent = sum(len(t) for _, t in clean)
        save_status(left - spent, limit, reset, spent)

def words_of(al):
    out, w, a, b = [], '', 0, 0
    for c, s, e in zip(al['characters'], al['character_start_times_seconds'], al['character_end_times_seconds']):
        if c.isspace():
            if w: out.append([w, round(a, 3), round(b, 3)])
            w = ''
        else:
            if not w: a = s
            w += c; b = e
    if w: out.append([w, round(a, 3), round(b, 3)])
    return out

# Delivery per line: a line may start with a mood in braces, e.g. "03|{wow} Thirty Earths!".
#   hook = curious question, fact = calm and clear, build = rising tension, wow = excited payoff, fun = playful
# multilingual_v2: mood -> (stability, style); lower stability + higher style = more expressive.
EL_MOODS = {'hook': (0.40, 0.35), 'fact': (0.55, 0.10), 'build': (0.45, 0.30), 'wow': (0.30, 0.60), 'fun': (0.35, 0.45)}
# v3-style models: mood -> audio tag written before the line
EL_TAGS = {'hook': '[curious]', 'fact': '', 'build': '[intrigued]', 'wow': '[excited]', 'fun': '[playful]'}
def strip_mood(t):
    import re
    m = re.match(r'\s*\{(\w+)\}\s*(.*)', t)
    return (m.group(1).lower(), m.group(2)) if m else ('', t)

def run_edge(lines, outdir, voice):
    for i, t in lines:
        mp3 = os.path.join(outdir, f'{i}.mp3')
        subprocess.run(['edge-tts', '--voice', voice, '--text', t, '--write-media', mp3], check=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp3, '-ar', '24000', '-ac', '1', os.path.join(outdir, f'{i}.wav')], check=True)
        os.remove(mp3)

def targets(eng, meta):
    if eng == 'xtts':
        sp = meta.get('speaker', 'Damien Black'); return [('xtts-' + sp.replace(' ', '_'), sp)]
    if eng == 'chatterbox':
        return [('chatterbox-' + r.strip(), r.strip()) for r in meta.get('refs', 'default').split(',')]
    if eng == 'elevenlabs':
        return [('elevenlabs-' + v.strip(), v.strip()) for v in meta.get('voices', 'George').split(',')]
    if eng == 'orpheus':
        return [('orpheus-' + v.strip(), v.strip()) for v in meta.get('voices', 'tara').split(',')]
    if eng == 'edge':
        return [('edge-' + v.strip(), v.strip()) for v in meta.get('voices', 'en-US-AndrewMultilingualNeural').split(',')]
    return [(eng, None)]

def cleanup(days=2):
    # dated requests (<channel>-YYYY-MM-DD-<slug>) and their output are removed after two days; test requests stay
    import datetime, re, shutil
    limit = datetime.date.today() - datetime.timedelta(days=days)
    n = 0
    for req in glob.glob('voice/requests/*.txt'):
        name = os.path.splitext(os.path.basename(req))[0]
        m = re.match(r'[a-z0-9]+-(\d{4})-(\d{2})-(\d{2})(-|$)', name)
        try:
            old = bool(m) and datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) < limit
        except ValueError:
            old = False
        if old:
            os.remove(req)
            shutil.rmtree(os.path.join('voice', 'out', name), ignore_errors=True)
            n += 1
    print('removed', n, 'old request(s)')

if len(sys.argv) > 1 and sys.argv[1] == '--cleanup':
    cleanup()
    sys.exit(0)

CHECK_ONLY = len(sys.argv) > 1 and sys.argv[1] == '--pending'   # prints how many outputs are missing, generates nothing
pending = 0
done = 0
for req in sorted(glob.glob('voice/requests/*.txt')):
    name = os.path.splitext(os.path.basename(req))[0]
    meta, lines = parse(req)
    engines = [e.strip() for e in meta.get('engine', 'xtts').split(',')]
    only = os.environ.get('ONLY_ENGINE')
    if only:
        engines = [e for e in engines if e == only]
    for eng in engines:
      for sub, arg in targets(eng, meta):
        outdir = os.path.join('voice', 'out', name, sub)
        if os.path.isdir(outdir) and len(glob.glob(os.path.join(outdir, '*.wav'))) >= len(lines):
            continue
        pending += 1
        if CHECK_ONLY:
            continue
        os.makedirs(outdir, exist_ok=True)
        print('generating', name, sub, flush=True)
        CURRENT = name
        try:
            if eng == 'xtts':
                run_xtts(lines, outdir, arg)
            elif eng == 'f5':
                run_f5(lines, outdir)
            elif eng == 'chatterbox':
                run_chatterbox(lines, outdir, arg, float(meta.get('exaggeration', '0.5')), float(meta.get('cfg', '0.5')))
            elif eng == 'edge':
                run_edge(lines, outdir, arg)
            elif eng == 'orpheus':
                run_orpheus(lines, outdir, arg)
            elif eng == 'elevenlabs':
                run_elevenlabs(lines, outdir, arg, float(meta.get('speed', '1.0')), meta.get('model', 'eleven_multilingual_v2'), meta.get('context', 'no').lower() in ('yes', 'true', '1'), meta.get('words', 'no').lower() in ('yes', 'true', '1'))
            done += 1
        except Exception as e:
            print('FAILED', name, sub, repr(e), flush=True)
if CHECK_ONLY:
    print(pending)
    sys.exit(0)
print('jobs done:', done)
