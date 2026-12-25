& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'

    $releaseUrl = if ($env:AUDIOQA_RELEASE_URL) { $env:AUDIOQA_RELEASE_URL } else { 'https://github.com/hippomasters/audio-qa-app/releases/latest/download' }
    $torchBackend = if ($env:AUDIOQA_TORCH_BACKEND) { $env:AUDIOQA_TORCH_BACKEND } else { 'auto' }
    $uvVersion = '0.14.0'
    $minGpuMiB = 7600
    $minDriver = 580
    $library = if ($env:AUDIOQA_HOME) { $env:AUDIOQA_HOME } else { Join-Path $env:LOCALAPPDATA 'audio-qa' }
    $first = -not (Test-Path (Join-Path $library 'app.sqlite'))
    $minDiskGB = if ($env:AUDIOQA_MIN_DISK_GB) { [int]$env:AUDIOQA_MIN_DISK_GB }
        elseif ($first) { 30 }
        else { 10 }

    function Test-Computer {
        if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw 'Audio Q&A needs a computer with an x86-64 processor. Nothing was installed.' }
        if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            throw 'Audio Q&A needs an NVIDIA graphics card with 8 GB of memory and the NVIDIA driver. None was found. Nothing was installed.'
        }
        $memory = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits |
            Where-Object { $_ -match '^\s*\d+\s*$' } | ForEach-Object { [int]$_ } | Sort-Object | Select-Object -Last 1
        if (-not $memory) { throw 'The NVIDIA driver does not work. Install or repair it, then run this command again. Nothing was installed.' }
        if ($memory -lt $minGpuMiB) {
            throw "Audio Q&A needs a graphics card with 8 GB of memory. This one has $([math]::Floor($memory / 1024)) GB. Nothing was installed."
        }
        $driver = & nvidia-smi --query-gpu=driver_version --format=csv,noheader |
            Where-Object { $_ -match '^\s*\d+(\.\d+)*\s*$' } | ForEach-Object { $_.Trim() } | Select-Object -First 1
        if (-not $driver) { throw 'The version of the NVIDIA driver could not be read. Repair the driver, then run this command again. Nothing was installed.' }
        if ([int]($driver -split '\.')[0] -lt $minDriver) {
            throw "Audio Q&A needs version $minDriver or newer of the NVIDIA driver. This computer has version $driver. Update the driver, restart the computer and run this command again. Nothing was installed."
        }
        $free = [math]::Floor((Get-Item $env:USERPROFILE).PSDrive.Free / 1e9)
        if ($free -lt $minDiskGB) { throw "Audio Q&A needs $minDiskGB GB of free disk space. There are $free GB. Nothing was installed." }
    }

    function Test-Uv {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { return $false }
        return [bool]((& uv tool install --help | Out-String) -match '--torch-backend')
    }

    function Get-ReleaseFile([string]$name, [string]$folder) {
        try { Invoke-WebRequest -UseBasicParsing "$releaseUrl/$name" -OutFile (Join-Path $folder $name) }
        catch { throw "The download of $name failed. Check the internet connection and run this command again." }
    }

    function Invoke-Checked([string]$message, [string]$program, [string[]]$arguments) {
        $ErrorActionPreference = 'Continue'
        & $program @arguments
        if ($LASTEXITCODE -ne 0) { throw $message }
    }

    $folder = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid())
    try {
        Test-Computer
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
        if (-not (Test-Uv)) {
            Write-Host 'Installing uv, the tool that installs Python programs...'
            Invoke-Checked 'uv could not be installed. Check the internet connection and run this command again.' 'powershell' @(
                '-NoProfile', '-ExecutionPolicy', 'ByPass', '-Command', "irm https://astral.sh/uv/$uvVersion/install.ps1 | iex")
        }

        Write-Host 'Downloading Audio Q&A...'
        New-Item -ItemType Directory $folder | Out-Null
        Get-ReleaseFile 'SHA256SUMS' $folder
        $sums = @{}
        foreach ($line in Get-Content (Join-Path $folder 'SHA256SUMS')) {
            $hash, $name = $line -split '\s+\*?', 2
            $sums[$name] = $hash
        }
        $wheel = $sums.Keys | Where-Object { $_ -like '*.whl' } | Select-Object -First 1
        foreach ($name in $wheel, 'constraints.txt') {
            Get-ReleaseFile $name $folder
            if ((Get-FileHash (Join-Path $folder $name) -Algorithm SHA256).Hash -ne $sums[$name]) {
                throw 'The downloaded files are damaged. Run this command again.'
            }
        }

        $program = Join-Path (& uv tool dir --bin) 'audio-qa.exe'
        if (Test-Path $program) { Invoke-Checked 'The running Audio Q&A could not be stopped. Quit it and run this command again.' $program @('stop') }

        Write-Host 'Installing. This downloads about 3 GB and can take several minutes...'
        Invoke-Checked 'The installation failed. The messages above show the reason.' 'uv' @(
            'tool', 'install', '--force', '--managed-python', '--python', '3.12', '--torch-backend', $torchBackend,
            '--constraints', (Join-Path $folder 'constraints.txt'), (Join-Path $folder $wheel))

        Invoke-Checked 'The Start menu entry could not be added.' $program @('shortcut')
        if ($first) { Invoke-Checked 'The start with the computer could not be set.' $program @('autostart', 'on') }
        Write-Host 'Audio Q&A is installed. You can open it from the Start menu.'
        Invoke-Checked 'Audio Q&A could not start.' $program @('open')
    }
    catch {
        Write-Host "`n$($_.Exception.Message)" -ForegroundColor Red
        $global:LASTEXITCODE = 1
    }
    finally {
        if (Test-Path $folder) { Remove-Item -Recurse -Force $folder }
    }
}
