param([Parameter(Mandatory=$true)][string]$InputDocument,
      [Parameter(Mandatory=$true)][string]$OutputPdf)
$ErrorActionPreference = 'Stop'
$paperWord = $null
$paperDocument = $null
try {
    $paperWord = New-Object -ComObject Word.Application
    Write-Output 'Started Word'
    $paperWord.Visible = $false
    $paperWord.DisplayAlerts = 0
    $paperDocument = $paperWord.Documents.Open($InputDocument, $false, $true)
    Write-Output 'Opened document'
    $paperDocument.ExportAsFixedFormat($OutputPdf, 17)
    Write-Output 'Exported PDF'
} catch {
    Write-Output $_.ScriptStackTrace
    Write-Output $_.Exception.ToString()
    throw
} finally {
    if ($null -ne $paperDocument) { $paperDocument.Close(0) }
    if ($null -ne $paperWord) { $paperWord.Quit() }
}
