// RAVE реконструирован заранее; гранулы, FOA и HRIR работают в SuperCollider.
(
~assetDir = (PathName(thisProcess.nowExecutingPath).pathOnly +/+ "../../data/sc_prototype").standardizePath;
~testMode = "FQP_SC_TEST".getenv;
if(File.exists(~assetDir +/+ "manifest.json").not) {
    "Нет data/sc_prototype; сначала запустите scripts/prepare_sc_prototype.py".error;
    1.exit;
};
s = Server.local;
s.options.sampleRate = 44100;
s.options.numOutputBusChannels = 2;
s.options.numInputBusChannels = 0; // Вход не нужен; не активировать микрофон при прослушивании в Bluetooth-наушниках.
s.options.memSize = 32768;
s.options.blockSize = 64;
s.latency = 0.1; // OSC-пакеты с меткой времени вместо немедленной отправки гранул.

~names = [\piano_C4, \piano_E4, \guitar];
~directions = ["front", "left", "back", "right", "up", "down"];
~sourceName = \piano_C4;
~grainMs = 120;
~hopMs = 60;
~sourceStepMs = 45;
~azStart = 0;
~azStep = 30;
~elevation = 0;
~volume = 0.4;
~mode = 1;
~running = false;

SynthDef(\fqpGrain, { |foaBus=16, normBus=20, buf=0, start=0, dur=0.12, az=0, el=0, amp=1,
    markerBus=0, marker=0|
    var phase, window, signal, azRad, elRad;
    phase = Line.ar(0, 1, dur, doneAction: 2);
    window = (1 - (phase * (2 * pi)).cos) * 0.5;
    signal = PlayBuf.ar(1, buf, BufRateScale.kr(buf), startPos: start) * window * amp;
    azRad = az * pi / 180;
    elRad = el * pi / 180;
    Out.ar(foaBus, [signal / sqrt(2), signal * elRad.cos * azRad.sin,
        signal * elRad.sin, signal * elRad.cos * azRad.cos]);
    Out.ar(normBus, window * amp.abs);
    Out.ar(markerBus, (DC.ar(1) - Delay1.ar(DC.ar(1))) * marker);
}).add;

SynthDef(\fqpOutput, { |foaBus=16, normBus=20, mode=1, volume=0.4, meter=0,
    probeBus=0, probe=0, speakerProbeBus=0, speakerProbe=0,
    foaProbeBus=0, foaProbe=0, monitorProbeBus=0, monitorProbe=0,
    outputProbeBus=0, outputProbe=0, outputMute=0,
    ir0L=0, ir1L=0, ir2L=0, ir3L=0, ir4L=0, ir5L=0,
    ir0R=0, ir1R=0, ir2R=0, ir3R=0, ir4R=0, ir5R=0|
    var foa, common, speakers, leftIR, rightIR, stereo, binaural, output, blend;
    foa = In.ar(foaBus, 4) / In.ar(normBus, 1).max(1);
    Out.ar(foaProbeBus, foa * foaProbe);
    common = foa[0] * sqrt(2) / 6;
    speakers = [
        common + (foa[3] * 0.5), common + (foa[1] * 0.5),
        common - (foa[3] * 0.5), common - (foa[1] * 0.5),
        common + (foa[2] * 0.5), common - (foa[2] * 0.5)
    ];
    Out.ar(speakerProbeBus, speakers * speakerProbe);
    leftIR = [ir0L, ir1L, ir2L, ir3L, ir4L, ir5L];
    rightIR = [ir0R, ir1R, ir2R, ir3R, ir4R, ir5R];
    stereo = [((foa[0] * sqrt(2)) + foa[1]) * 0.5,
        ((foa[0] * sqrt(2)) - foa[1]) * 0.5];
    binaural = [
        Mix.fill(6, { |i| PartConv.ar(speakers[i], 512, leftIR[i]) }),
        Mix.fill(6, { |i| PartConv.ar(speakers[i], 512, rightIR[i]) })
    ];
    SendReply.kr(Impulse.kr(8) * meter, '/fqp/binaural',
        [Amplitude.kr(binaural[0]), Amplitude.kr(binaural[1])]);
    Out.ar(probeBus, binaural * probe);
    // Смена декодера и уровня не должна мгновенно обрывать сигнал.
    blend = Lag.kr(mode, 0.03);
    // В sclang бинарные операторы имеют одинаковый приоритет: каждое слагаемое в скобках.
    output = [
        (stereo[0] * (1 - blend)) + (binaural[0] * blend),
        (stereo[1] * (1 - blend)) + (binaural[1] * blend)
    ];
    Out.ar(monitorProbeBus, [
        stereo[0], stereo[1], output[0], output[1],
        binaural[0] * blend, binaural[1] * blend
    ] * monitorProbe);
    output = Limiter.ar(output * Lag.kr(volume, 0.02), 0.85);
    Out.ar(outputProbeBus, output * outputProbe);
    Out.ar(0, output * (1 - outputMute));
}).add;
SynthDef(\fqpMeter, { |foaBus=16|
    SendReply.kr(Impulse.kr(8), '/fqp/level', [Amplitude.kr(In.ar(foaBus, 1))]);
}).add;
SynthDef(\fqpCapture, { |foaBus=16, normBus=20, target=0|
    var foa = In.ar(foaBus, 4) / In.ar(normBus, 1).max(1);
    RecordBuf.ar(foa, target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpCaptureRaw, { |foaBus=16, target=0|
    RecordBuf.ar(In.ar(foaBus, 4), target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpCaptureMono, { |inputBus=16, target=0|
    RecordBuf.ar(In.ar(inputBus, 1), target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpCaptureStereo, { |inputBus=16, target=0|
    RecordBuf.ar(In.ar(inputBus, 2), target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpCaptureFour, { |inputBus=16, target=0|
    RecordBuf.ar(In.ar(inputBus, 4), target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpCaptureSix, { |inputBus=16, target=0|
    RecordBuf.ar(In.ar(inputBus, 6), target, loop: 0, doneAction: 2);
}).add;
SynthDef(\fqpIRProbe, { |outBus=16, irL=0, irR=0|
    var impulse = DC.ar(1) - Delay1.ar(DC.ar(1));
    Line.kr(0, 1, 0.2, doneAction: 2);
    Out.ar(outBus, [PartConv.ar(impulse, 512, irL), PartConv.ar(impulse, 512, irR)]);
}).add;

~stop = {
    ~running = false;
    if(~routine.notNil) { ~routine.stop; ~routine = nil };
};
~start = {
    ~stop.value;
    ~running = true;
    ~routine = Routine({
        var index = 0, buf, grainFrames, sourceStep, startFrame, args;
        while { ~running } {
            buf = ~sources[~sourceName];
            grainFrames = (~grainMs * s.sampleRate / 1000).round.asInteger.clip(3, buf.numFrames);
            sourceStep = (~sourceStepMs * s.sampleRate / 1000).round.asInteger.max(1);
            startFrame = (index * sourceStep) % (buf.numFrames - grainFrames + 1);
            if(~testMode == "motion") {
                ("FQP_SC_EVENT " ++ index ++ " " ++ Main.elapsedTime ++ " "
                    ++ startFrame ++ " " ++ ((~azStart + (index * ~azStep)) % 360)).postln;
            };
            args = [
                \foaBus, ~foaBus.index, \normBus, ~normBus.index, \buf, buf.bufnum,
                \start, startFrame, \dur, grainFrames / s.sampleRate,
                \az, (~azStart + (index * ~azStep)) % 360, \el, ~elevation, \amp, 1
            ];
            if(~testMode == "motion") {
                args = args ++ [\markerBus, ~markerBus.index, \marker, 1];
            };
            s.bind({ Synth.tail(~grainGroup, \fqpGrain, args) });
            index = index + 1;
            (~hopMs / 1000).wait;
        };
    }).play(TempoClock.default);
};
~cleanup = {
    ~stop.value;
    if(~grainGroup.notNil) { ~grainGroup.freeAll };
    if(~master.notNil) { ~master.free };
    if(~grainGroup.notNil) { ~grainGroup.free };
    if(~decodeGroup.notNil) { ~decodeGroup.free };
    if(~sources.notNil) { ~sources.values.do(_.free) };
    if(~irSpec.notNil) { ~irSpec.do(_.free) };
    if(~foaBus.notNil) { ~foaBus.free };
    if(~normBus.notNil) { ~normBus.free };
    if(~probeBus.notNil) { ~probeBus.free };
    if(~speakerBus.notNil) { ~speakerBus.free };
    if(~foaProbeBus.notNil) { ~foaProbeBus.free };
    if(~monitorProbeBus.notNil) { ~monitorProbeBus.free };
    if(~outputProbeBus.notNil) { ~outputProbeBus.free };
    if(~markerBus.notNil) { ~markerBus.free };
};

if(~testMode == "check") {
    "FQP_SC_DEFS_OK".postln;
    0.exit;
} {
    if((~testMode == "smoke") or: { (~testMode == "load") or: {
        (~testMode == "dense") or: { (~testMode == "endurance") or: {
            (~testMode == "motion") or: { ~testMode == "gui" } } }
    } }) {
        ~volume = 0
    };
    if(~testMode == "load") {
        ~grainMs = 120;
        ~hopMs = 60;
    };
    if(~testMode == "dense") {
        ~grainMs = 120;
        ~hopMs = 10;
        ~sourceStepMs = 10;
    };
    s.waitForBoot({
        Routine({
            var raw, irArgs, win, button, menu, modeButton, sliderRow;
            ~sources = IdentityDictionary.new;
            ~names.do { |name|
                ~sources[name] = Buffer.read(s, ~assetDir +/+ ("source_" ++ name.asString ++ ".wav"));
            };
            raw = Array.new;
            ~directions.do { |name|
                ["L", "R"].do { |ear|
                    raw = raw.add(Buffer.read(s, ~assetDir +/+ ("hrir_" ++ name ++ "_" ++ ear ++ ".wav")));
                };
            };
            s.sync;
            ~irSpec = raw.collect { |buffer|
                var prepared;
                prepared = Buffer.alloc(s, PartConv.calcBufSize(512, buffer), 1);
                prepared.preparePartConv(buffer, 512);
                prepared
            };
            s.sync;
            raw.do(_.free);
            ~foaBus = Bus.audio(s, 4);
            ~normBus = Bus.audio(s, 1);
            ~grainGroup = Group.head(s);
            ~decodeGroup = Group.after(~grainGroup);
            irArgs = Array.new;
            6.do { |i|
                irArgs = irArgs.add(("ir" ++ i ++ "L").asSymbol).add(~irSpec[i * 2].bufnum);
                irArgs = irArgs.add(("ir" ++ i ++ "R").asSymbol).add(~irSpec[i * 2 + 1].bufnum);
            };
            ~master = Synth.head(~decodeGroup, \fqpOutput, [
                \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                \mode, ~mode, \volume, ~volume,
                \outputMute, (~testMode == "verify").if(1, 0)
            ] ++ irArgs);
            "FQP_SC_READY".postln;
            if(~testMode == "motion") {
                var motionPath, markerPath;
                motionPath = (PathName(thisProcess.nowExecutingPath).pathOnly
                    +/+ "../../outputs/sc_validation/motion_raw_foa.wav").standardizePath;
                markerPath = (PathName(thisProcess.nowExecutingPath).pathOnly
                    +/+ "../../outputs/sc_validation/motion_markers.wav").standardizePath;
                ~captureBuffer = Buffer.alloc(s, s.sampleRate.asInteger * 2, 4);
                ~markerBuffer = Buffer.alloc(s, s.sampleRate.asInteger * 2, 1);
                ~markerBus = Bus.audio(s, 1);
                s.sync;
                Synth.head(~decodeGroup, \fqpCaptureRaw, [
                    \foaBus, ~foaBus.index, \target, ~captureBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureMono, [
                    \inputBus, ~markerBus.index, \target, ~markerBuffer.bufnum
                ]);
                ("FQP_SC_TEMPO " ++ TempoClock.default.tempo ++ " LATENCY " ++ s.latency).postln;
                ~start.value;
                1.25.wait;
                ~stop.value;
                0.9.wait;
                ~captureBuffer.write(motionPath, "WAV", "float");
                ~markerBuffer.write(markerPath, "WAV", "float");
                s.sync;
                ~captureBuffer.free;
                ~markerBuffer.free;
                ~cleanup.value;
                s.quit;
                ("FQP_SC_MOTION_CAPTURE " ++ motionPath).postln;
                ("FQP_SC_MOTION_CAPTURE " ++ markerPath).postln;
                0.exit;
            };
            if(~testMode == "verify") {
                var captureDir, capturePath, overlapPath, binauralPath, irPath, speakerPath, masterFoaPath, monitorPath, mode1Path, outputPath, mode1OutputPath;
                captureDir = (PathName(thisProcess.nowExecutingPath).pathOnly
                    +/+ "../../outputs/sc_validation").standardizePath;
                File.mkdir(captureDir);
                capturePath = captureDir +/+ "foa_left.wav";
                binauralPath = captureDir +/+ "binaural_left.wav";
                speakerPath = captureDir +/+ "speakers_left.wav";
                masterFoaPath = captureDir +/+ "master_foa_left.wav";
                monitorPath = captureDir +/+ "stereo_monitor_left.wav";
                mode1Path = captureDir +/+ "binaural_mode_left.wav";
                outputPath = captureDir +/+ "stereo_output_left.wav";
                mode1OutputPath = captureDir +/+ "binaural_output_left.wav";
                ~captureBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 4);
                ~stereoBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 2);
                ~speakerBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 6);
                ~masterFoaBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 4);
                ~monitorBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 6);
                ~outputBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 2);
                ~probeBus = Bus.audio(s, 2);
                ~speakerBus = Bus.audio(s, 6);
                ~foaProbeBus = Bus.audio(s, 4);
                ~monitorProbeBus = Bus.audio(s, 6);
                ~outputProbeBus = Bus.audio(s, 2);
                s.sync;
                ~master.set(\probeBus, ~probeBus.index, \probe, 1,
                    \speakerProbeBus, ~speakerBus.index, \speakerProbe, 1,
                    \foaProbeBus, ~foaProbeBus.index, \foaProbe, 1,
                    \monitorProbeBus, ~monitorProbeBus.index, \monitorProbe, 1,
                    \outputProbeBus, ~outputProbeBus.index, \outputProbe, 1,
                    \mode, 0);
                Synth.head(~decodeGroup, \fqpCapture, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \target, ~captureBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureStereo, [
                    \inputBus, ~probeBus.index, \target, ~stereoBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureSix, [
                    \inputBus, ~speakerBus.index, \target, ~speakerBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureFour, [
                    \inputBus, ~foaProbeBus.index, \target, ~masterFoaBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureSix, [
                    \inputBus, ~monitorProbeBus.index, \target, ~monitorBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureStereo, [
                    \inputBus, ~outputProbeBus.index, \target, ~outputBuffer.bufnum
                ]);
                0.05.wait;
                Synth.tail(~grainGroup, \fqpGrain, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \buf, ~sources[\piano_C4].bufnum, \start, 16000,
                    \dur, 0.12, \az, 90, \el, 0, \amp, 1
                ]);
                0.55.wait;
                ~captureBuffer.write(capturePath, "WAV", "float");
                ~stereoBuffer.write(binauralPath, "WAV", "float");
                ~speakerBuffer.write(speakerPath, "WAV", "float");
                ~masterFoaBuffer.write(masterFoaPath, "WAV", "float");
                ~monitorBuffer.write(monitorPath, "WAV", "float");
                ~outputBuffer.write(outputPath, "WAV", "float");
                s.sync;
                ~captureBuffer.free;
                ~stereoBuffer.free;
                ~speakerBuffer.free;
                ~masterFoaBuffer.free;
                ~monitorBuffer.free;
                ~outputBuffer.free;
                ~master.set(\probe, 0, \speakerProbe, 0, \foaProbe, 0, \monitorProbe, 0);
                ~master.set(\mode, 1, \probe, 1, \monitorProbe, 1);
                0.2.wait;
                ~monitorBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 6);
                ~stereoBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 2);
                ~outputBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 2);
                s.sync;
                Synth.tail(~decodeGroup, \fqpCaptureSix, [
                    \inputBus, ~monitorProbeBus.index, \target, ~monitorBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureStereo, [
                    \inputBus, ~probeBus.index, \target, ~stereoBuffer.bufnum
                ]);
                Synth.tail(~decodeGroup, \fqpCaptureStereo, [
                    \inputBus, ~outputProbeBus.index, \target, ~outputBuffer.bufnum
                ]);
                0.05.wait;
                Synth.tail(~grainGroup, \fqpGrain, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \buf, ~sources[\piano_C4].bufnum, \start, 16000,
                    \dur, 0.12, \az, 90, \el, 0, \amp, 1
                ]);
                0.55.wait;
                ~monitorBuffer.write(mode1Path, "WAV", "float");
                // Та же временная сетка, что и при записи после переключателя.
                ~stereoBuffer.write(captureDir +/+ "binaural_mode_reference.wav", "WAV", "float");
                ~outputBuffer.write(mode1OutputPath, "WAV", "float");
                s.sync;
                ~monitorBuffer.free;
                ~stereoBuffer.free;
                ~outputBuffer.free;
                ~master.set(\probe, 0, \monitorProbe, 0);
                overlapPath = captureDir +/+ "foa_overlap.wav";
                ~captureBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 4);
                s.sync;
                Synth.head(~decodeGroup, \fqpCapture, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \target, ~captureBuffer.bufnum
                ]);
                0.05.wait;
                s.makeBundle(0, {
                    [0, 90].do { |angle|
                        Synth.tail(~grainGroup, \fqpGrain, [
                            \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                            \buf, ~sources[\piano_C4].bufnum, \start, 16000,
                            \dur, 0.12, \az, angle, \el, 0, \amp, 1
                        ]);
                    };
                });
                0.55.wait;
                ~captureBuffer.write(overlapPath, "WAV", "float");
                s.sync;
                ~captureBuffer.free;
                irPath = captureDir +/+ "hrir_probe.wav";
                ~stereoBuffer = Buffer.alloc(s, (s.sampleRate * 0.5).asInteger, 2);
                s.sync;
                Synth.tail(~decodeGroup, \fqpCaptureStereo, [
                    \inputBus, ~probeBus.index, \target, ~stereoBuffer.bufnum
                ]);
                s.makeBundle(0, {
                    Synth.after(~master, \fqpIRProbe, [
                        \outBus, ~probeBus.index,
                        \irL, ~irSpec[2].bufnum, \irR, ~irSpec[3].bufnum
                    ]);
                });
                0.55.wait;
                ~stereoBuffer.write(irPath, "WAV", "float");
                s.sync;
                ~stereoBuffer.free;
                ~cleanup.value;
                s.quit;
                ("FQP_SC_CAPTURE " ++ capturePath).postln;
                ("FQP_SC_CAPTURE " ++ binauralPath).postln;
                ("FQP_SC_CAPTURE " ++ speakerPath).postln;
                ("FQP_SC_CAPTURE " ++ masterFoaPath).postln;
                ("FQP_SC_CAPTURE " ++ monitorPath).postln;
                ("FQP_SC_CAPTURE " ++ mode1Path).postln;
                ("FQP_SC_CAPTURE " ++ outputPath).postln;
                ("FQP_SC_CAPTURE " ++ mode1OutputPath).postln;
                ("FQP_SC_CAPTURE " ++ overlapPath).postln;
                ("FQP_SC_CAPTURE " ++ irPath).postln;
                0.exit;
            } {
            if((~testMode == "smoke") or: {
                (~testMode == "load") or: {
                    (~testMode == "dense") or: { ~testMode == "endurance" } }
            }) {
                ~smokePeak = 0;
                ~smokeBinaural = [0, 0];
                OSCdef(\fqpSmokeMeter, { |message|
                    ~smokePeak = ~smokePeak.max(message[3]);
                }, '/fqp/level');
                OSCdef(\fqpSmokeBinaural, { |message|
                    ~smokeBinaural[0] = ~smokeBinaural[0].max(message[3]);
                    ~smokeBinaural[1] = ~smokeBinaural[1].max(message[4]);
                }, '/fqp/binaural');
                ~meter = Synth.head(~decodeGroup, \fqpMeter, [\foaBus, ~foaBus.index]);
                ~master.set(\meter, 1);
                ~start.value;
                if(~testMode == "endurance") {
                    "FQP_SC_ENDURANCE_PHASE_60MS".postln;
                    15.wait;
                    ~hopMs = 30;
                    ~sourceName = \guitar;
                    ~master.set(\mode, 0);
                    "FQP_SC_ENDURANCE_PHASE_30MS".postln;
                    15.wait;
                    ~hopMs = 10;
                    ~sourceStepMs = 10;
                    ~sourceName = \piano_E4;
                    ~master.set(\mode, 1);
                    "FQP_SC_ENDURANCE_PHASE_10MS".postln;
                    15.wait;
                };
                if(~testMode == "load") {
                    "FQP_SC_LOAD_START".postln;
                    4.wait;
                    "FQP_SC_LOAD_SWITCH_1".postln;
                    ~sourceName = \guitar;
                    ~azStep = -45;
                    ~master.set(\mode, 0);
                    4.wait;
                    "FQP_SC_LOAD_SWITCH_2".postln;
                    ~sourceName = \piano_E4;
                    ~master.set(\mode, 1);
                    4.wait;
                } {
                    3.wait;
                };
                ("FQP_SC_CPU_AVG_PEAK " ++ s.avgCPU ++ " " ++ s.peakCPU).postln;
                ~meter.free;
                OSCdef(\fqpSmokeMeter).free;
                OSCdef(\fqpSmokeBinaural).free;
                ~cleanup.value;
                s.quit;
                ("FQP_SC_FOA_LEVEL " ++ ~smokePeak).postln;
                ("FQP_SC_BINAURAL_LEVEL " ++ ~smokeBinaural).postln;
                if((~smokePeak > 0.00001) and: { ~smokeBinaural.minItem > 0.00001 }) {
                    "FQP_SC_SMOKE_OK".postln;
                    0.exit;
                } {
                    "FQP_SC_SMOKE_SILENT".error;
                    1.exit;
                };
            } {
                ~guiSliders = IdentityDictionary.new;
                sliderRow = { |key, label, y, low, high, initial, setter|
                    var title, slider, text;
                    title = StaticText(win, Rect(12, y, 150, 22)).string_(label);
                    slider = Slider(win, Rect(165, y, 235, 22));
                    text = StaticText(win, Rect(410, y, 70, 22));
                    slider.value = (initial - low) / (high - low);
                    text.string = initial.asString;
                    slider.action = { |view|
                        var value = (low + (view.value * (high - low))).round(0.1);
                        setter.value(value);
                        text.string = value.asString;
                    };
                    ~guiSliders[key] = slider;
                };
                {
                    win = Window("Гранулярный синтез — подготовленные источники", Rect(150, 120, 500, 365));
                    StaticText(win, Rect(12, 10, 110, 22)).string_("Источник RAVE");
                    menu = PopUpMenu(win, Rect(130, 10, 170, 22)).items_(~names.collect(_.asString));
                    menu.action = { |view| ~sourceName = ~names[view.value] };
                    button = Button(win, Rect(320, 10, 160, 25))
                        .states_([["Запуск"], ["Стоп"]])
                        .action_({ |view| if(view.value == 1) { ~start.value } { ~stop.value } });
                    sliderRow.value(\grain, "Длина гранулы, мс", 48, 30, 250, ~grainMs, { |v| ~grainMs = v });
                    sliderRow.value(\hop, "Шаг, мс", 80, 30, 150, ~hopMs, { |v| ~hopMs = v });
                    sliderRow.value(\sourceStep, "Шаг источника, мс", 112, 5, 120, ~sourceStepMs, { |v| ~sourceStepMs = v });
                    sliderRow.value(\azimuth, "Начальный азимут, °", 144, 0, 359, ~azStart, { |v| ~azStart = v });
                    sliderRow.value(\azStep, "Угол на гранулу, °", 176, -90, 90, ~azStep, { |v| ~azStep = v });
                    sliderRow.value(\elevation, "Высота, °", 208, -60, 60, ~elevation, { |v| ~elevation = v });
                    sliderRow.value(\volume, "Громкость", 240, 0, 0.8, ~volume, { |v|
                        ~volume = v; ~master.set(\volume, v)
                    });
                    modeButton = Button(win, Rect(12, 280, 468, 26))
                        .states_([["Бинауральный SADIE II"], ["Только стереомонитор"]])
                        .action_({ |view| ~mode = 1 - view.value; ~master.set(\mode, ~mode) });
                    StaticText(win, Rect(12, 313, 480, 40))
                        .string_("Источники подготовлены заранее. Перед/зад не подтверждены на слух.");
                    win.onClose = { ~cleanup.value };
                    win.front;
                    if(~testMode == "gui") {
                        ~guiPeak = 0;
                        OSCdef(\fqpGuiMeter, { |message|
                            ~guiPeak = ~guiPeak.max(message[3]);
                        }, '/fqp/level');
                        ~guiMeter = Synth.head(~decodeGroup, \fqpMeter, [\foaBus, ~foaBus.index]);
                        AppClock.sched(0.3, {
                            button.valueAction = 1;
                            nil
                        });
                        AppClock.sched(1, {
                            menu.valueAction = 1;
                            modeButton.valueAction = 1;
                            ~guiSliders[\grain].valueAction = 0.5;
                            ~guiSliders[\hop].valueAction = 0.5;
                            ~guiSliders[\sourceStep].valueAction = 0.5;
                            ~guiSliders[\azimuth].valueAction = 0.5;
                            ~guiSliders[\azStep].valueAction = 0.75;
                            ~guiSliders[\elevation].valueAction = 0.75;
                            ~guiSliders[\volume].valueAction = 0;
                            nil
                        });
                        AppClock.sched(2.5, {
                            button.valueAction = 0;
                            ~guiMeter.free;
                            OSCdef(\fqpGuiMeter).free;
                            win.close;
                            s.quit;
                            ("FQP_SC_GUI_FOA_LEVEL " ++ ~guiPeak).postln;
                            if((~guiPeak > 0.00001) and: { ~sourceName == \piano_E4 }
                                and: { ~mode == 0 } and: { ~running.not }
                                and: { (~grainMs - 140).abs < 0.11 }
                                and: { (~hopMs - 90).abs < 0.11 }
                                and: { (~sourceStepMs - 62.5).abs < 0.11 }
                                and: { (~azStart - 179.5).abs < 0.11 }
                                and: { (~azStep - 45).abs < 0.11 }
                                and: { (~elevation - 30).abs < 0.11 }
                                and: { ~volume == 0 }) {
                                "FQP_SC_GUI_OK".postln;
                                0.exit;
                            } {
                                "FQP_SC_GUI_FAILED".error;
                                1.exit;
                            };
                            nil
                        });
                    };
                }.defer;
            };
            };
        }).play(AppClock);
    });
};
)
