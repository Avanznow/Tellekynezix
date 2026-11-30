param([Parameter(Mandatory=$true)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$synth = $null
try {
    Add-Type -AssemblyName System.Speech
    $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    $voices = @($synth.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en'
    })
    if ($voices.Count -eq 0) { throw 'No enabled English synthesis voice is available in this runtime.' }
    $directory = [System.IO.Path]::GetFullPath($OutputDirectory)
    [System.IO.Directory]::CreateDirectory($directory) | Out-Null
    $trials = @()
    $phrases = @('walk forward','walk backward','turn left','turn right','stop','sit down','stand up')
    $index = 0
    for ($repeat = 0; $repeat -lt 5; $repeat++) {
        $voice = $voices[$repeat % $voices.Count].VoiceInfo
        $synth.SelectVoice($voice.Name)
        $synth.Rate = $repeat - 2
        foreach ($phrase in $phrases) {
            $index++
            $path = Join-Path $directory ('voice-{0:D3}.wav' -f $index)
            $synth.SetOutputToWaveFile($path)
            $synth.Speak($phrase)
            $synth.SetOutputToNull()
            $trials += @{ category='command'; intended=$phrase; file=$path;
                          voice=$voice.Name; culture=$voice.Culture.Name; rate=$synth.Rate }
        }
    }
    $synth.Rate = 0
    foreach ($phrase in @('purple sandwich','weather forecast','open the calendar','play music','good morning')) {
        $index++
        $path = Join-Path $directory ('negative-{0:D3}.wav' -f $index)
        $synth.SetOutputToWaveFile($path)
        $synth.Speak($phrase)
        $synth.SetOutputToNull()
        $trials += @{ category='unrelated'; intended=$phrase; file=$path;
                      voice=$voice.Name; culture=$voice.Culture.Name; rate=0 }
    }
    # Two seconds of 16 kHz, mono, 16-bit PCM silence; no microphone input.
    $path = Join-Path $directory 'silence.wav'
    & (Join-Path $PSScriptRoot 'write_silence.ps1') -OutputFile $path
    $trials += @{category='silence'; intended=''; file=$path; voice='none'; culture=''; rate=0}
    @{trials=$trials} | ConvertTo-Json -Depth 4 -Compress
} catch {
    @{error=$_.Exception.Message} | ConvertTo-Json -Compress
    exit 1
} finally {
    if ($null -ne $synth) { $synth.Dispose() }
}
