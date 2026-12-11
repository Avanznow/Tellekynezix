param([Parameter(Mandatory=$true)][string]$OutputFile)
$ErrorActionPreference = 'Stop'
$stream = [System.IO.File]::Create($OutputFile)
$writer = [System.IO.BinaryWriter]::new($stream)
try {
    $data = [byte[]]::new(64000)
    $writer.Write([System.Text.Encoding]::ASCII.GetBytes('RIFF'))
    $writer.Write([int](36 + $data.Length))
    $writer.Write([System.Text.Encoding]::ASCII.GetBytes('WAVEfmt '))
    $writer.Write([int]16); $writer.Write([System.Int16]1); $writer.Write([System.Int16]1)
    $writer.Write([int]16000); $writer.Write([int]32000)
    $writer.Write([System.Int16]2); $writer.Write([System.Int16]16)
    $writer.Write([System.Text.Encoding]::ASCII.GetBytes('data'))
    $writer.Write([int]$data.Length); $writer.Write($data)
} finally { $writer.Dispose(); $stream.Dispose() }
