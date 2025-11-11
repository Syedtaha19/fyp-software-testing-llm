#!/usr/bin/env python3
"""
Test Case Execution and Analysis Framework
Analyzes generated vs expected test cases with compilation and semantic checks
"""

import json
import re
from typing import Dict, List, Tuple
from dataclasses import dataclass
from collections import Counter

@dataclass
class TestAnalysis:
    sample_id: int
    compiles: bool
    syntax_errors: List[str]
    semantic_match: float
    assertion_coverage: Dict[str, any]
    test_patterns: Dict[str, bool]
    quality_score: float
    recommendations: List[str]

class JavaTestAnalyzer:
    """Analyzes Java test code for quality, completeness, and correctness"""
    
    def __init__(self):
        self.assertion_patterns = {
            'assertEquals': r'assertEquals\s*\(',
            'assertNotNull': r'assertNotNull\s*\(',
            'assertTrue': r'assertTrue\s*\(',
            'assertFalse': r'assertFalse\s*\(',
            'assertThrows': r'assertThrows\s*\(',
            'assertNotEquals': r'assertNotEquals\s*\(',
            'assertNull': r'assertNull\s*\(',
            'assertArrayEquals': r'assertArrayEquals\s*\('
        }
        
    def extract_method_signature(self, code: str) -> str:
        """Extract the test method signature"""
        match = re.search(r'@Test\s+public\s+void\s+(\w+)\s*\(', code)
        return match.group(1) if match else "unknown"
    
    def extract_assertions(self, code: str) -> Dict[str, int]:
        """Count different types of assertions"""
        assertions = {}
        for assertion_type, pattern in self.assertion_patterns.items():
            count = len(re.findall(pattern, code))
            if count > 0:
                assertions[assertion_type] = count
        return assertions
    
    def check_test_annotation(self, code: str) -> bool:
        """Check if @Test annotation is present"""
        return '@Test' in code
    
    def check_method_naming(self, code: str) -> Tuple[bool, str]:
        """Check if method follows naming conventions"""
        method_name = self.extract_method_signature(code)
        
        if method_name.startswith('test'):
            return True, "Follows 'test' prefix convention"
        elif re.match(r'^[a-z][a-zA-Z0-9_]*$', method_name):
            return True, "Valid camelCase naming"
        else:
            return False, "Non-standard naming convention"
    
    def check_variable_initialization(self, code: str) -> Dict[str, any]:
        """Check for proper variable initialization and setup"""
        patterns = {
            'has_variable_declaration': bool(re.search(r'\b\w+\s+\w+\s*=', code)),
            'has_method_call': bool(re.search(r'\w+\.\w+\s*\(', code)),
            'has_new_instance': bool(re.search(r'new\s+\w+', code)),
        }
        return patterns
    
    def analyze_semantic_similarity(self, expected: str, generated: str) -> float:
        """
        Calculate semantic similarity based on structural elements
        Returns score between 0 and 1
        """
        score = 0.0
        max_score = 7.0
        
        # 1. Test annotation present
        if self.check_test_annotation(generated):
            score += 1.0
        
        # 2. Method name similarity
        exp_method = self.extract_method_signature(expected)
        gen_method = self.extract_method_signature(generated)
        if exp_method.lower() in gen_method.lower() or gen_method.lower() in exp_method.lower():
            score += 1.0
        
        # 3. Assertion presence
        exp_assertions = self.extract_assertions(expected)
        gen_assertions = self.extract_assertions(generated)
        if exp_assertions and gen_assertions:
            score += 1.0
        
        # 4. Similar assertion types
        common_assertions = set(exp_assertions.keys()) & set(gen_assertions.keys())
        if common_assertions:
            score += 0.5 * (len(common_assertions) / max(len(exp_assertions), 1))
        
        # 5. Variable initialization patterns
        exp_vars = self.check_variable_initialization(expected)
        gen_vars = self.check_variable_initialization(generated)
        matching_patterns = sum(1 for k in exp_vars if exp_vars[k] == gen_vars[k])
        score += (matching_patterns / len(exp_vars)) * 1.0
        
        # 6. Method call similarity
        exp_calls = re.findall(r'\w+\.\w+\s*\(', expected)
        gen_calls = re.findall(r'\w+\.\w+\s*\(', generated)
        if exp_calls and gen_calls:
            common_calls = set(exp_calls) & set(gen_calls)
            score += (len(common_calls) / max(len(exp_calls), len(gen_calls))) * 1.0
        
        # 7. Code structure similarity (braces, semicolons)
        exp_structure = Counter(c for c in expected if c in '{};()')
        gen_structure = Counter(c for c in generated if c in '{};()')
        if exp_structure and gen_structure:
            total_chars = sum(exp_structure.values())
            matching_chars = sum(min(exp_structure[c], gen_structure[c]) for c in exp_structure)
            score += (matching_chars / total_chars) * 1.5
        
        return score / max_score
    
    def check_syntax_errors(self, code: str) -> List[str]:
        """Detect common Java syntax errors"""
        errors = []
        
        # Check for balanced braces
        if code.count('{') != code.count('}'):
            errors.append("Unbalanced curly braces")
        
        # Check for balanced parentheses
        if code.count('(') != code.count(')'):
            errors.append("Unbalanced parentheses")
        
        # Check for @Test annotation
        if '@Test' not in code:
            errors.append("Missing @Test annotation")
        
        # Check for method signature
        if not re.search(r'public\s+void\s+\w+\s*\(', code):
            errors.append("Invalid or missing method signature")
        
        # Check for assertions
        has_assertion = any(re.search(pattern, code) for pattern in self.assertion_patterns.values())
        if not has_assertion:
            errors.append("No assertions found in test")
        
        # Check for extremely long method signatures (likely incomplete)
        if len(code) > 2000 and code.count(';') < 2:
            errors.append("Unusually long code without proper statements (possible truncation)")
        
        return errors
    
    def calculate_quality_score(self, analysis_data: Dict) -> float:
        """Calculate overall quality score (0-100)"""
        score = 100.0
        
        # Syntax errors penalty
        score -= len(analysis_data['syntax_errors']) * 10
        
        # No assertions major penalty
        if not analysis_data['assertions']:
            score -= 30
        
        # Semantic similarity bonus
        score += analysis_data['semantic_similarity'] * 20
        
        # Test patterns bonus
        patterns = analysis_data['test_patterns']
        if patterns['has_test_annotation']:
            score += 5
        if patterns['proper_naming']:
            score += 5
        if patterns['has_method_call']:
            score += 5
        
        return max(0, min(100, score))
    
    def generate_recommendations(self, analysis_data: Dict, expected: str, generated: str) -> List[str]:
        """Generate actionable recommendations for improvement"""
        recommendations = []
        
        if analysis_data['syntax_errors']:
            recommendations.append(f"Fix {len(analysis_data['syntax_errors'])} syntax error(s)")
        
        if not analysis_data['assertions']:
            recommendations.append("Add assertions to validate test behavior")
        
        if analysis_data['semantic_similarity'] < 0.5:
            recommendations.append("Improve structural similarity to expected test pattern")
        
        exp_assertions = self.extract_assertions(expected)
        gen_assertions = self.extract_assertions(generated)
        missing_assertions = set(exp_assertions.keys()) - set(gen_assertions.keys())
        if missing_assertions:
            recommendations.append(f"Consider adding: {', '.join(missing_assertions)}")
        
        if not analysis_data['test_patterns']['proper_naming']:
            recommendations.append("Follow standard test naming conventions (e.g., 'testMethodName')")
        
        if len(generated) > 1500:
            recommendations.append("Generated test appears too verbose or contains errors")
        
        return recommendations
    
    def analyze_test(self, sample: Dict) -> TestAnalysis:
        """Perform comprehensive analysis of a test sample"""
        expected = sample['expected']
        generated = sample['generated']
        
        # Extract assertions
        assertions = self.extract_assertions(generated)
        
        # Check test patterns
        has_annotation = self.check_test_annotation(generated)
        proper_naming, naming_note = self.check_method_naming(generated)
        var_patterns = self.check_variable_initialization(generated)
        
        test_patterns = {
            'has_test_annotation': has_annotation,
            'proper_naming': proper_naming,
            'naming_note': naming_note,
            **var_patterns
        }
        
        # Check syntax
        syntax_errors = self.check_syntax_errors(generated)
        compiles = len(syntax_errors) == 0
        
        # Semantic analysis
        semantic_similarity = self.analyze_semantic_similarity(expected, generated)
        
        # Build analysis data
        analysis_data = {
            'syntax_errors': syntax_errors,
            'assertions': assertions,
            'test_patterns': test_patterns,
            'semantic_similarity': semantic_similarity
        }
        
        # Calculate quality
        quality_score = self.calculate_quality_score(analysis_data)
        
        # Generate recommendations
        recommendations = self.generate_recommendations(analysis_data, expected, generated)
        
        return TestAnalysis(
            sample_id=sample['sample_id'],
            compiles=compiles,
            syntax_errors=syntax_errors,
            semantic_match=semantic_similarity,
            assertion_coverage={'types': assertions, 'count': sum(assertions.values())},
            test_patterns=test_patterns,
            quality_score=quality_score,
            recommendations=recommendations
        )

def run_analysis(samples_file: str) -> Dict:
    """Run complete analysis on all samples"""
    with open(samples_file, 'r') as f:
        samples = json.load(f)
    
    analyzer = JavaTestAnalyzer()
    results = []
    
    # Statistics accumulators
    total_samples = len(samples)
    compilable_count = 0
    total_quality = 0
    total_semantic = 0
    assertion_types_used = Counter()
    common_errors = Counter()
    
    print("=" * 80)
    print("RUNNING TEST CASE ANALYSIS")
    print("=" * 80)
    
    for sample in samples:
        analysis = analyzer.analyze_test(sample)
        results.append(analysis)
        
        # Update statistics
        if analysis.compiles:
            compilable_count += 1
        total_quality += analysis.quality_score
        total_semantic += analysis.semantic_match
        
        for assertion_type in analysis.assertion_coverage['types'].keys():
            assertion_types_used[assertion_type] += 1
        
        for error in analysis.syntax_errors:
            common_errors[error] += 1
        
        # Print individual result
        print(f"\n{'─' * 80}")
        print(f"Sample {analysis.sample_id}: Quality Score = {analysis.quality_score:.1f}/100")
        print(f"├─ Compilable: {'✓' if analysis.compiles else '✗'}")
        print(f"├─ Semantic Match: {analysis.semantic_match * 100:.1f}%")
        print(f"├─ Assertions: {analysis.assertion_coverage['count']} "
              f"({', '.join(analysis.assertion_coverage['types'].keys()) or 'None'})")
        
        if analysis.syntax_errors:
            print(f"├─ Syntax Errors: {len(analysis.syntax_errors)}")
            for error in analysis.syntax_errors[:3]:  # Show max 3
                print(f"│  • {error}")
        
        if analysis.recommendations:
            print(f"└─ Recommendations:")
            for rec in analysis.recommendations[:3]:  # Show max 3
                print(f"   • {rec}")
    
    # Calculate summary statistics
    avg_quality = total_quality / total_samples
    avg_semantic = total_semantic / total_samples
    compilation_rate = (compilable_count / total_samples) * 100
    
    # Prepare summary
    summary = {
        'total_samples': total_samples,
        'compilable_count': compilable_count,
        'compilation_rate': compilation_rate,
        'average_quality_score': avg_quality,
        'average_semantic_match': avg_semantic * 100,
        'assertion_types_distribution': dict(assertion_types_used),
        'common_errors': dict(common_errors.most_common(5)),
        'detailed_results': [
            {
                'sample_id': r.sample_id,
                'compiles': r.compiles,
                'quality_score': r.quality_score,
                'semantic_match': r.semantic_match * 100,
                'assertions': r.assertion_coverage,
                'syntax_errors': r.syntax_errors,
                'recommendations': r.recommendations
            } for r in results
        ]
    }
    
    return summary

def print_summary_report(summary: Dict):
    """Print a formatted summary report"""
    print("\n" + "=" * 80)
    print("ANALYSIS SUMMARY REPORT")
    print("=" * 80)
    print(f"\nTotal Samples Analyzed: {summary['total_samples']}")
    print(f"Compilable Tests: {summary['compilable_count']} ({summary['compilation_rate']:.1f}%)")
    print(f"Average Quality Score: {summary['average_quality_score']:.2f}/100")
    print(f"Average Semantic Match: {summary['average_semantic_match']:.2f}%")
    
    print("\n" + "─" * 80)
    print("ASSERTION TYPE DISTRIBUTION")
    print("─" * 80)
    for assertion_type, count in sorted(summary['assertion_types_distribution'].items(), 
                                        key=lambda x: x[1], reverse=True):
        print(f"  {assertion_type}: {count} samples")
    
    if summary['common_errors']:
        print("\n" + "─" * 80)
        print("MOST COMMON ERRORS")
        print("─" * 80)
        for error, count in summary['common_errors'].items():
            print(f"  {error}: {count} occurrences")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    # Run analysis
    summary = run_analysis('/workspace/finetuning/evaluation_samples.json')
    
    # Print summary
    print_summary_report(summary)
    
    # Save detailed results
    output_file = '/home/claude/test_analysis_results.json'
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Detailed results saved to: {output_file}")
    print("=" * 80)
