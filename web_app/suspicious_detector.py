#!/usr/bin/env python3
"""
Suspicious File Detection System
================================

This module provides comprehensive file analysis to detect suspicious files,
malware indicators, and security threats beyond just deepfake detection.
"""

import os
import hashlib
import magic
import mimetypes
from pathlib import Path
import json
import time
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class SuspiciousFileDetector:
    """Detects suspicious files based on multiple security indicators."""
    
    def __init__(self):
        self.suspicious_extensions = {
            'executable': ['.exe', '.bat', '.cmd', '.com', '.pif', '.scr', '.vbs', '.js', '.jar'],
            'archive': ['.zip', '.rar', '.7z', '.tar', '.gz', '.bz2'],
            'document': ['.doc', '.docx', '.pdf', '.rtf', '.xls', '.xlsx', '.ppt', '.pptx'],
            'script': ['.py', '.sh', '.ps1', '.bash', '.zsh', '.fish']
        }
        
        self.suspicious_patterns = [
            'virus', 'malware', 'trojan', 'spyware', 'keylogger',
            'backdoor', 'rootkit', 'worm', 'ransomware', 'adware'
        ]
        
        self.risk_levels = {
            'LOW': 'green',
            'MEDIUM': 'yellow', 
            'HIGH': 'red',
            'CRITICAL': 'red'
        }
    
    def analyze_file(self, file_path: str) -> Dict:
        """Comprehensive file analysis for suspicious indicators."""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                return {'error': 'File not found'}
            
            # Basic file information
            file_info = self._get_file_info(file_path)
            
            # Security analysis
            security_analysis = self._analyze_security(file_path)
            
            # Risk assessment
            risk_level = self._assess_risk(security_analysis)
            
            # Generate report
            report = {
                'file_info': file_info,
                'security_analysis': security_analysis,
                'risk_assessment': {
                    'level': risk_level,
                    'color': self.risk_levels.get(risk_level, 'gray'),
                    'score': self._calculate_risk_score(security_analysis),
                    'indicators': self._get_risk_indicators(security_analysis)
                },
                'recommendations': self._get_recommendations(risk_level, security_analysis),
                'timestamp': time.time()
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error analyzing file {file_path}: {e}")
            return {'error': str(e)}
    
    def _get_file_info(self, file_path: Path) -> Dict:
        """Extract basic file information."""
        stat = file_path.stat()
        
        return {
            'name': file_path.name,
            'size': stat.st_size,
            'size_mb': round(stat.st_size / (1024 * 1024), 2),
            'extension': file_path.suffix.lower(),
            'mime_type': self._get_mime_type(file_path),
            'created': stat.st_ctime,
            'modified': stat.st_mtime,
            'permissions': oct(stat.st_mode)[-3:],
            'hash': self._calculate_hash(file_path)
        }
    
    def _get_mime_type(self, file_path: Path) -> str:
        """Get MIME type of file."""
        try:
            mime_type, _ = mimetypes.guess_type(str(file_path))
            if mime_type is None:
                # Use python-magic for more accurate detection
                mime_type = magic.from_file(str(file_path), mime=True)
            return mime_type or 'unknown'
        except:
            return 'unknown'
    
    def _calculate_hash(self, file_path: Path) -> str:
        """Calculate SHA-256 hash of file."""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except:
            return 'unknown'
    
    def _analyze_security(self, file_path: Path) -> Dict:
        """Analyze file for security threats."""
        analysis = {
            'suspicious_extension': False,
            'executable_content': False,
            'suspicious_patterns': [],
            'file_size_anomaly': False,
            'permission_anomaly': False,
            'mime_type_mismatch': False,
            'archive_analysis': {},
            'threat_indicators': []
        }
        
        # Check file extension
        ext = file_path.suffix.lower()
        if ext in self.suspicious_extensions['executable']:
            analysis['suspicious_extension'] = True
            analysis['threat_indicators'].append('Executable file extension')
        
        # Check for suspicious patterns in filename
        filename_lower = file_path.name.lower()
        for pattern in self.suspicious_patterns:
            if pattern in filename_lower:
                analysis['suspicious_patterns'].append(pattern)
                analysis['threat_indicators'].append(f'Suspicious pattern: {pattern}')
        
        # Check file size anomalies
        file_size = file_path.stat().st_size
        if ext in self.suspicious_extensions['document'] and file_size > 50 * 1024 * 1024:  # > 50MB
            analysis['file_size_anomaly'] = True
            analysis['threat_indicators'].append('Unusually large document file')
        
        # Check permissions
        stat = file_path.stat()
        if oct(stat.st_mode)[-3:] in ['755', '777']:
            analysis['permission_anomaly'] = True
            analysis['threat_indicators'].append('Suspicious file permissions')
        
        # Check MIME type mismatch
        expected_mime = self._get_expected_mime(ext)
        actual_mime = self._get_mime_type(file_path)
        if expected_mime and actual_mime and expected_mime != actual_mime:
            analysis['mime_type_mismatch'] = True
            analysis['threat_indicators'].append('MIME type mismatch')
        
        # Archive analysis
        if ext in self.suspicious_extensions['archive']:
            analysis['archive_analysis'] = self._analyze_archive(file_path)
        
        return analysis
    
    def _get_expected_mime(self, extension: str) -> str:
        """Get expected MIME type for file extension."""
        mime_map = {
            '.pdf': 'application/pdf',
            '.doc': 'application/msword',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.xls': 'application/vnd.ms-excel',
            '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            '.exe': 'application/x-msdownload',
            '.zip': 'application/zip',
            '.rar': 'application/vnd.rar',
            '.7z': 'application/x-7z-compressed'
        }
        return mime_map.get(extension)
    
    def _analyze_archive(self, file_path: Path) -> Dict:
        """Analyze archive files for suspicious content."""
        # This is a simplified analysis - in production you'd want to actually extract and scan contents
        return {
            'archive_type': file_path.suffix.lower(),
            'compression_ratio': 'unknown',
            'contents_analysis': 'requires_extraction',
            'suspicious': False
        }
    
    def _assess_risk(self, security_analysis: Dict) -> str:
        """Assess overall risk level based on security analysis."""
        risk_score = 0
        
        if security_analysis['suspicious_extension']:
            risk_score += 3
        if security_analysis['file_size_anomaly']:
            risk_score += 2
        if security_analysis['permission_anomaly']:
            risk_score += 2
        if security_analysis['mime_type_mismatch']:
            risk_score += 2
        if security_analysis['suspicious_patterns']:
            risk_score += len(security_analysis['suspicious_patterns'])
        
        if risk_score >= 5:
            return 'CRITICAL'
        elif risk_score >= 3:
            return 'HIGH'
        elif risk_score >= 1:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _calculate_risk_score(self, security_analysis: Dict) -> int:
        """Calculate numerical risk score (0-100)."""
        score = 0
        
        if security_analysis['suspicious_extension']:
            score += 25
        if security_analysis['file_size_anomaly']:
            score += 20
        if security_analysis['permission_anomaly']:
            score += 20
        if security_analysis['mime_type_mismatch']:
            score += 15
        if security_analysis['suspicious_patterns']:
            score += len(security_analysis['suspicious_patterns']) * 10
        
        return min(score, 100)
    
    def _get_risk_indicators(self, security_analysis: Dict) -> List[str]:
        """Get list of risk indicators."""
        indicators = []
        
        if security_analysis['suspicious_extension']:
            indicators.append('Executable file type')
        if security_analysis['file_size_anomaly']:
            indicators.append('Unusual file size')
        if security_analysis['permission_anomaly']:
            indicators.append('Suspicious permissions')
        if security_analysis['mime_type_mismatch']:
            indicators.append('Content type mismatch')
        if security_analysis['suspicious_patterns']:
            indicators.append(f'Suspicious patterns: {", ".join(security_analysis["suspicious_patterns"])}')
        
        return indicators
    
    def _get_recommendations(self, risk_level: str, security_analysis: Dict) -> List[str]:
        """Get security recommendations based on risk level."""
        recommendations = []
        
        if risk_level in ['HIGH', 'CRITICAL']:
            recommendations.append('Do not open this file')
            recommendations.append('Scan with antivirus software')
            recommendations.append('Report to IT security team')
        
        if security_analysis['suspicious_extension']:
            recommendations.append('Verify file source before execution')
        
        if security_analysis['mime_type_mismatch']:
            recommendations.append('File may be disguised - verify contents')
        
        if security_analysis['archive_analysis']:
            recommendations.append('Extract and scan archive contents')
        
        if risk_level == 'LOW':
            recommendations.append('File appears safe but remain vigilant')
        
        return recommendations

# Example usage
if __name__ == "__main__":
    detector = SuspiciousFileDetector()
    
    # Test with a sample file
    test_file = "test_file.txt"
    if os.path.exists(test_file):
        result = detector.analyze_file(test_file)
        print(json.dumps(result, indent=2))
    else:
        print("Test file not found")
