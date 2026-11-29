$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$deckPath = Join-Path $projectRoot 'output\arafat made pdf\Color_Constancy_Thesis_Progress_Expanded_With_Notes.pptx'
$content = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'arafat_speaker_content.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$buildPath = Join-Path $PSScriptRoot '.build\arafat_revision'
$originalRender = Get-Content -LiteralPath (Join-Path $buildPath 'source\render.json') -Raw | ConvertFrom-Json
$updatedRender = Get-Content -LiteralPath (Join-Path $buildPath 'revised\render.json') -Raw | ConvertFrom-Json
$powerPoint = $null
$presentation = $null
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $presentation = $powerPoint.Presentations.Open($deckPath, -1, 0, 0)
    $slides = @()
    for ($number = 1; $number -le 6; $number++) {
        $slide = $presentation.Slides.Item($number)
        $text = @()
        foreach ($shape in $slide.NotesPage.Shapes) {
            if ($shape.HasTextFrame -eq -1) { $text += $shape.TextFrame.TextRange.Text }
        }
        $noteText = $text -join "`n"
        if (-not $noteText.Contains($content.slides[$number-1].script)) {
            throw ('PowerPoint did not expose the expected speaker script on slide ' + $number)
        }
        $source = $originalRender.slides[$number-1]
        $updated = $updatedRender.slides[$number-1]
        if ($source.main_effects -ne $updated.main_effects -or $source.interactive_sequences -ne $updated.interactive_sequences) {
            throw ('Animation counts differ on slide ' + $number)
        }
        $slides += [ordered]@{
            slide=$number
            notes_script_verified=$true
            main_effects=$updated.main_effects
            interactive_sequences=$updated.interactive_sequences
        }
    }
    [ordered]@{status='PASS'; native_powerpoint_notes_verified=6; native_animation_counts_unchanged=$true; slides=$slides} |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $buildPath 'native_notes_verification.json') -Encoding UTF8
    Write-Output 'PASS: PowerPoint reads all six scripts and preserves native animation counts'
}
finally {
    if ($null -ne $presentation) {
        $presentation.Close()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($presentation)
    }
    if ($null -ne $powerPoint) {
        if ($powerPoint.Presentations.Count -eq 0) { $powerPoint.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($powerPoint)
    }
}
